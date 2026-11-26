"""Shared preprocessing for the training table and for cube prediction (Phase 2, v02).

Both pipelines import this module so that a pixel read from a cube and a row of the
training table go through exactly the same steps, in the same order:

    0. storage dtype       float32 (as stored in the cubes; makes CSV rows bit-identical)
    1. band selection      select_bands()        canonical wavelength file, asserted order
    2. nodata handling     -9999 / non-finite    -> status 'void' / 'partial_nodata'
    3. pixel rules         any selected band > HIGH_VALUE_MAX          -> 'high_rule'
                           > NEG_FRACTION_MAX of selected bands negative -> 'neg_rule'
    4. dtype               float64, C-contiguous, shape asserted

Cube-level exclusion (EXCLUDED_CUBES) happens before any of this: rows/cubes listed there are
never used (status 'excluded_cube' in the table; the prediction side skips the cube).

Versions: v01 = negative rule only (canonical_bands_v01 / training_table_v01);
          v02 = adds the high-value rule (canonical_bands_v02 / training_table_v02);
          v03 = adds EXCLUDED_CUBES (canonical_bands_v03 / training_table_v03).
                           (no clipping anywhere: values are passed through unchanged)

`preprocess_spectra()` runs 1-4. The zero/near-zero-variance filter is applied once, at
build time, when the canonical wavelength file is written (`variance_filter()`), so at
run time it is already part of step 1.

Pixel lookup (`point_to_pixel`) and cube I/O (`cube_grid`, `read_pixels`) live here too.
Import-time dependencies are numpy only: the module must import in both base_geo
(numpy 1.24, opens the .nc cubes) and BioScape_SK_202511 (numpy 2.0, loads the models).
h5py / pyproj are imported inside the functions that need them.
"""
import json
from datetime import datetime
from pathlib import Path

import numpy as np

# ── Configuration ──────────────────────────────────────────────────────────────────────
SEED = 42

# Inclusive wavelength windows (nm) removed before anything else.
DROP_WINDOWS_NM = [(0.0, 412.0), (1350.0, 1424.0), (1800.0, 1979.0)]

VOID_VALUE = -9999.0
STORAGE_DTYPE = np.float32       # dtype of reflectance as stored in the cubes
NEG_FRACTION_MAX = 0.10          # pixel excluded if MORE than this fraction of bands < 0
HIGH_VALUE_MAX = 1.0             # pixel excluded if ANY band is above this reflectance
WAVELENGTH_TOL_NM = 0.05
VARIANCE_STD_THRESHOLD = 1e-6    # build time: bands with std below this are dropped

SAMPLE_CRS = "EPSG:32734"        # CRS of the sample-point shapefile
PREPROCESSING_VERSION = "v03"
CANONICAL_BANDS_PATH = Path(__file__).with_name("canonical_bands_v03.json")

# Cubes never used, for training or prediction (scid -> reason). Evidence:
# Pipeline_continuity_tests/Phase2/cube_high_values_v01.* and PHASE2_REPORT.md (D2).
EXCLUDED_CUBES = {
    "ang20231025t084701_000": "corrupt: 70.4% of valid pixels have a band > 1.0 (max ~1e5) in one contiguous "
                              "region; unflagged pixels deviate 2-4x more than normal from other cubes",
    "ang20231110t064703_007": "corrupt: 64.4% of valid pixels have a band > 1.0 (max ~3.6e5) in one contiguous region",
}

STATUS_OK = "ok"
STATUS_NO_CUBE = "no_cube"
STATUS_OUT_OF_EXTENT = "out_of_extent"
STATUS_VOID = "void"
STATUS_PARTIAL_NODATA = "partial_nodata"
STATUS_NEG_RULE = "neg_rule"
STATUS_HIGH_RULE = "high_rule"
STATUS_EXCLUDED_CUBE = "excluded_cube"
STATUS_EXCLUDED_SAMPLE = "excluded_sample"

# Sample-group exclusion (training table v04; sensitivity comparison, control_12). A group is a
# (class_code, note) pair of the sample shapefile; note None/NaN is written "(none)". Applied to
# whole points (all their cube rows), in training AND evaluation, before any spectral rule.
# The spectral preprocessing above (bands, pixel rules) is unchanged: PREPROCESSING_VERSION stays v03.
# v03 (no sample exclusion) remains the canonical baseline until decided otherwise.
_SAMPLE_GROUP_REASONS = {
    ("A", "anomaly"): "flagged 'anomaly' at labelling time",
    ("E", "unsure"): "flagged 'unsure' at labelling time",
    ("E", "NLC_Eucalyptus_added_overlaps_IF"): "ambiguous label source (Eucalyptus added where it overlaps Indigenous Forest)",
    ("A", "(none)"): "suspect in VHR spot checks",
    ("P", "(none)"): "suspect in VHR spot checks",
}
EXCLUDED_SAMPLE_GROUPS = {
    "excl4": {g: _SAMPLE_GROUP_REASONS[g] for g in [("A", "(none)"), ("A", "anomaly"), ("E", "unsure"),
                                                    ("E", "NLC_Eucalyptus_added_overlaps_IF")]},
    "excl5": {g: _SAMPLE_GROUP_REASONS[g] for g in [("A", "(none)"), ("A", "anomaly"), ("E", "unsure"),
                                                    ("E", "NLC_Eucalyptus_added_overlaps_IF"), ("P", "(none)")]},
}


def excluded_cube_reason(cube_name):
    """Reason string if the cube (scid or file name) is in EXCLUDED_CUBES, else None."""
    for scid, reason in EXCLUDED_CUBES.items():
        if str(cube_name).startswith(scid):
            return reason
    return None


def excluded_sample_reason(class_code, note, variant):
    """Reason string if (class_code, note) is excluded in sample-exclusion `variant`, else None."""
    note = "(none)" if note is None or (isinstance(note, float) and np.isnan(note)) else str(note)
    return EXCLUDED_SAMPLE_GROUPS[variant].get((str(class_code), note))


# ── Wavelengths ────────────────────────────────────────────────────────────────────────
def band_label(wavelength):
    """Column name for a band: the float32 value's shortest repr (e.g. '377.19565')."""
    return str(np.float32(wavelength))


def window_keep_mask(wavelengths, windows=DROP_WINDOWS_NM):
    """Boolean mask, True for bands outside every (inclusive) drop window."""
    wl = np.asarray(wavelengths, dtype=np.float64)
    drop = np.zeros(wl.shape, dtype=bool)
    for lo, hi in windows:
        drop |= (wl >= lo) & (wl <= hi)
    return ~drop


def variance_filter(X, threshold=VARIANCE_STD_THRESHOLD):
    """Return (keep_mask, per-band std) for a (n_rows, n_bands) array; std < threshold is dropped."""
    std = np.nanstd(np.asarray(X, dtype=np.float64), axis=0)
    return std >= threshold, std


def save_canonical_wavelengths(wavelengths, info, path=CANONICAL_BANDS_PATH):
    """Write the canonical band list. Refuses to overwrite an existing file."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"{path} already exists; bump the version instead of overwriting")
    wl = np.asarray(wavelengths, dtype=np.float64)
    if np.any(np.diff(wl) <= 0):
        raise ValueError("canonical wavelengths must be strictly ascending")
    payload = {
        "wavelengths_nm": [float(w) for w in wl],
        "band_labels": [band_label(w) for w in wl],
        "n_bands": int(len(wl)),
        "created": datetime.now().isoformat(timespec="seconds"),
        **info,
    }
    path.write_text(json.dumps(payload, indent=2))
    return path


def load_canonical_wavelengths(path=CANONICAL_BANDS_PATH):
    """Load the canonical wavelengths (float64, strictly ascending)."""
    wl = np.asarray(json.loads(Path(path).read_text())["wavelengths_nm"], dtype=np.float64)
    if np.any(np.diff(wl) <= 0):
        raise ValueError(f"canonical wavelengths in {path} are not strictly ascending")
    return wl


def select_bands(source_wavelengths, keep_wavelengths, tol=WAVELENGTH_TOL_NM):
    """Indices into `source_wavelengths` for each of `keep_wavelengths`, in that order.

    Raises if any kept band has no source band within `tol`, or if the matched indices are
    not strictly increasing (reordered or duplicated bands). There is deliberately no
    fallback to configured ranges.
    """
    src = np.asarray(source_wavelengths, dtype=np.float64)
    keep = np.asarray(keep_wavelengths, dtype=np.float64)
    if np.any(np.diff(keep) <= 0):
        raise ValueError("keep_wavelengths must be strictly ascending")
    diffs = np.abs(src[:, None] - keep[None, :])
    idx = diffs.argmin(axis=0)
    worst = diffs[idx, np.arange(len(keep))]
    if np.any(worst > tol):
        missing = keep[worst > tol]
        raise ValueError(f"{len(missing)} kept bands have no source band within {tol} nm: {missing[:5]}")
    if np.any(np.diff(idx) <= 0):
        raise ValueError("matched source bands are not in strictly increasing order")
    return idx


# ── Steps 1-4 ──────────────────────────────────────────────────────────────────────────
def preprocess_spectra(raw, source_wavelengths, keep_wavelengths=None):
    """Run band selection, nodata handling, the pixel rule and the float64 cast.

    raw: (n, n_source_bands) spectra as read (one row per table row or cube pixel).
    Returns (X, status, neg_fraction):
      X            (n, n_kept) float64, values unchanged apart from the cast
      status       (n,) object array of STATUS_* strings; only 'ok' rows are usable
      neg_fraction (n,) fraction of kept bands < 0 (ignoring -9999)
    """
    if keep_wavelengths is None:
        keep_wavelengths = load_canonical_wavelengths()
    # 0. storage dtype: cubes store float32. A table row read from CSV parses to float64 that
    #    differs from the stored value by representation noise (~1e-9 relative); the cast
    #    recovers the exact stored value, so both paths enter step 1 bit-identical.
    raw = np.asarray(raw, dtype=STORAGE_DTYPE)
    if raw.ndim != 2 or raw.shape[1] != len(source_wavelengths):
        raise ValueError(f"raw must be (n, {len(source_wavelengths)}), got {raw.shape}")

    # 1. band selection
    sel = raw[:, select_bands(source_wavelengths, keep_wavelengths)]
    n_bands = sel.shape[1]

    # 2. nodata
    is_void_value = sel == VOID_VALUE
    nonfinite = ~np.isfinite(sel)
    void = is_void_value.all(axis=1)
    partial = (is_void_value | nonfinite).any(axis=1) & ~void

    # 3. pixel rules (NaN compares False, so it never counts as negative or high)
    negative = (sel < 0) & ~is_void_value
    neg_fraction = negative.sum(axis=1) / n_bands
    neg_rule = (neg_fraction > NEG_FRACTION_MAX) & ~void & ~partial
    high_rule = (sel > HIGH_VALUE_MAX).any(axis=1) & ~void & ~partial

    # precedence (last assignment wins): void > partial_nodata > high_rule > neg_rule
    status = np.full(len(sel), STATUS_OK, dtype=object)
    status[neg_rule] = STATUS_NEG_RULE
    status[high_rule] = STATUS_HIGH_RULE
    status[partial] = STATUS_PARTIAL_NODATA
    status[void] = STATUS_VOID

    # 4. dtype + shape + memory layout. Always C-contiguous: a pandas .values input is
    #    column-major, a cube is row-major, and BLAS sums in a layout-dependent order, so without
    #    this, identical inputs transform to outputs differing at ~1e-15 (Phase 2 parity test).
    X = np.ascontiguousarray(sel, dtype=np.float64)
    assert X.shape == (len(raw), len(keep_wavelengths)), X.shape
    return X, status, neg_fraction


def cube_to_rows(cube_values):
    """(bands, ny, nx) cube array -> (ny*nx, bands) rows, row-major over (y, x)."""
    n_bands = cube_values.shape[0]
    return cube_values.reshape(n_bands, -1).T


# ── Pixel lookup ───────────────────────────────────────────────────────────────────────
def reproject_points(x, y, src_crs, dst_crs):
    """Reproject coordinate arrays (always_xy). Returns copies if the CRSs are equal."""
    from pyproj import CRS, Transformer
    src, dst = CRS.from_user_input(src_crs), CRS.from_user_input(dst_crs)
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    if src == dst:
        return x.copy(), y.copy()
    return Transformer.from_crs(src, dst, always_xy=True).transform(x, y)


def point_to_pixel(x, y, easting, northing):
    """Pixel (row, col) containing each point, plus an `inside` mask.

    `easting`/`northing` are the cube's pixel-centre coordinates (regular grid, northing
    descending). The pixel is the one whose edges contain the point, which is the same as
    the nearest pixel centre. Points outside the outer pixel edges get inside=False.
    """
    e = np.asarray(easting, dtype=np.float64)
    n = np.asarray(northing, dtype=np.float64)
    dx = (e[-1] - e[0]) / (len(e) - 1)
    dy = (n[-1] - n[0]) / (len(n) - 1)
    if not (np.allclose(np.diff(e), dx, atol=1e-3) and np.allclose(np.diff(n), dy, atol=1e-3)):
        raise ValueError("cube grid is not regular")
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    col = np.floor((x - (e[0] - dx / 2)) / dx).astype(np.int64)
    row = np.floor((y - (n[0] - dy / 2)) / dy).astype(np.int64)
    inside = (col >= 0) & (col < len(e)) & (row >= 0) & (row < len(n))
    return row, col, inside


# ── Cube I/O (base_geo only) ───────────────────────────────────────────────────────────
def cube_grid(cube_path):
    """Read a cube's wavelengths, pixel-centre easting/northing and CRS (WKT) with h5py."""
    import h5py
    with h5py.File(cube_path, "r") as f:
        attrs = f["transverse_mercator"].attrs
        wkt = attrs.get("spatial_ref", attrs.get("crs_wkt"))
        if isinstance(wkt, bytes):
            wkt = wkt.decode()
        return {
            "wavelengths": f["reflectance/wavelength"][:].astype(np.float64),
            "easting": f["easting"][:],
            "northing": f["northing"][:],
            "crs_wkt": wkt,
            "shape": f["reflectance/reflectance"].shape,
        }


def read_pixels(cube_path, rows, cols):
    """Raw spectra (n, bands) float32 at (rows, cols), as stored; nothing is altered.

    Points are grouped by storage chunk tile so each compressed chunk is read once.
    """
    import h5py
    rows, cols = np.asarray(rows, dtype=np.int64), np.asarray(cols, dtype=np.int64)
    with h5py.File(cube_path, "r") as f:
        ds = f["reflectance/reflectance"]
        n_bands = ds.shape[0]
        out = np.empty((len(rows), n_bands), dtype=np.float32)
        th, tw = (ds.chunks[1], ds.chunks[2]) if ds.chunks else (256, 256)
        tiles = {}
        for i, (r, c) in enumerate(zip(rows, cols)):
            tiles.setdefault((r // th, c // tw), []).append(i)
        for members in tiles.values():
            members = np.asarray(members)
            r0, r1 = rows[members].min(), rows[members].max() + 1
            c0, c1 = cols[members].min(), cols[members].max() + 1
            block = ds[:, r0:r1, c0:c1]
            out[members] = block[:, rows[members] - r0, cols[members] - c0].T
    return out
