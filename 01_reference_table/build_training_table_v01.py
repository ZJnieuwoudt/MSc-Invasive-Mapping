"""Re-extract the training table from the AVIRIS-NG cubes (Phase 2, Task 1b). Run in base_geo.

One row per shapefile row = one (TARGET_FID, scid) pair. Pixel lookup, band selection and
pixel rules come from common/preprocessing.py, the same module the prediction side uses.

Stages (run in order):
    python build_training_table_v01.py extract [--limit N]   reads cubes -> cache (slow)
    python build_training_table_v01.py finalize               canonical bands + final table

`extract` caches raw spectra (float32, as stored) for:
    - every row with a scid, at the shapefile GEOMETRY (main table)
    - the moved points' rows at their old X/Y attribute location (diagnostic for Task 1c)
`finalize` builds the canonical band file (windows + variance filter), assigns statuses,
and writes the final table + metadata.
"""
import argparse
import hashlib
import json
import logging
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from common import preprocessing as pp  # noqa: E402
from common import config as C  # noqa: E402

# ── Configuration ──────────────────────────────────────────────────────────────────────
SHAPEFILE = C.path("sample_points")
CUBE_FOLDER = C.path("cubes_dir")
OUT_DIR = C.path("tables_dir")
OUT_TABLE = OUT_DIR / "training_table_v01_20261109.csv"
OUT_META = OUT_DIR / "training_table_v01_20261109_meta.json"
DIAG_DIR = C.path("work_dir")
CACHE_DIR = DIAG_DIR / "cache"
ATTRXY_TABLE = DIAG_DIR / "attrxy_spectra_v01.csv"
MOVED_POINTS_TABLE = DIAG_DIR / "moved_points_gt30m_v01.csv"
MOVED_THRESHOLD_M = 1.0          # geometry vs X/Y field distance that counts as "moved"
MOVED_REPORT_M = 30.0            # moved points listed for checking against aerial imagery

log = logging.getLogger("build_training_table")


def setup_logging(name):
    DIAG_DIR.mkdir(parents=True, exist_ok=True)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%H:%M:%S")
    log.setLevel(logging.INFO)
    for h in (logging.FileHandler(DIAG_DIR / name, mode="a", encoding="utf-8"), logging.StreamHandler(sys.stdout)):
        h.setFormatter(fmt)
        log.addHandler(h)


def md5(path):
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def load_points():
    """Shapefile rows with geometry coords, old X/Y attribute coords and the moved flag."""
    import geopandas as gpd
    gdf = gpd.read_file(SHAPEFILE)
    if gdf.crs.to_epsg() != 32734:
        raise ValueError(f"unexpected shapefile CRS {gdf.crs}")
    df = pd.DataFrame(gdf.drop(columns="geometry"))
    df["easting"] = gdf.geometry.x.values
    df["northing"] = gdf.geometry.y.values
    df["attr_x"] = df["X"].astype(str).str.replace(",", ".").astype(float)
    df["attr_y"] = df["Y"].astype(str).str.replace(",", ".").astype(float)
    df["moved_dist_m"] = np.hypot(df.easting - df.attr_x, df.northing - df.attr_y)
    df["moved_point"] = df.moved_dist_m > MOVED_THRESHOLD_M
    df["row_id"] = np.arange(len(df))
    return df


def map_scids_to_cubes(scids, cubes):
    """scid -> cube path, using the prediction script's rule (cube stem startswith scid)."""
    mapping, missing = {}, []
    for scid in scids:
        hits = [c for c in cubes if c.stem.startswith(str(scid))]
        if len(hits) == 1:
            mapping[scid] = hits[0]
        elif not hits:
            missing.append(scid)
        else:
            raise ValueError(f"scid {scid} matches {len(hits)} cubes: {[h.name for h in hits]}")
    return mapping, missing


# ── Stage 1: extract ───────────────────────────────────────────────────────────────────
def extract(limit=None):
    setup_logging("build_training_table_v01_extract.log")
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    pts = load_points()
    has_cube = pts.scid.notna()
    log.info(f"shapefile rows={len(pts)} points={pts.TARGET_FID.nunique()}; "
             f"no scid (Join_Count=0) rows={int((~has_cube).sum())}")

    cubes = sorted(CUBE_FOLDER.glob("*.nc"))
    scids = sorted(pts.loc[has_cube, "scid"].unique())
    mapping, missing = map_scids_to_cubes(scids, cubes)
    log.info(f"distinct scids={len(scids)}, cube files on disk={len(cubes)}, missing cubes={len(missing)} {missing}")
    if limit:
        scids = scids[:limit]

    work = pts[has_cube & pts.scid.isin(scids)]
    n_src = None
    geo_spec, attr_spec, rows_info, cube_info = {}, {}, [], []
    t_start = time.time()
    for k, scid in enumerate(scids, 1):
        t0 = time.time()
        cube_path = mapping[scid]
        grid = pp.cube_grid(cube_path)
        from pyproj import CRS
        epsg = CRS.from_wkt(grid["crs_wkt"]).to_epsg()
        if n_src is None:
            ref_wl, n_src = grid["wavelengths"], len(grid["wavelengths"])
        wl_diff = float(np.abs(grid["wavelengths"] - ref_wl).max()) if len(grid["wavelengths"]) == n_src else np.inf
        sub = work[work.scid == scid]

        # main: geometry
        x, y = pp.reproject_points(sub.easting, sub.northing, pp.SAMPLE_CRS, grid["crs_wkt"])
        r, c, inside = pp.point_to_pixel(x, y, grid["easting"], grid["northing"])
        if inside.any():
            spec = pp.read_pixels(cube_path, r[inside], c[inside])
            for rid, s in zip(sub.row_id.values[inside], spec):
                geo_spec[rid] = s
        for rid, rr, cc, ins in zip(sub.row_id, r, c, inside):
            rows_info.append((rid, cube_path.name, epsg, int(rr), int(cc), bool(ins)))

        # diagnostic: moved rows at their old X/Y attribute location
        mv = sub[sub.moved_point]
        if len(mv):
            ax, ay = pp.reproject_points(mv.attr_x, mv.attr_y, pp.SAMPLE_CRS, grid["crs_wkt"])
            ar, ac, ains = pp.point_to_pixel(ax, ay, grid["easting"], grid["northing"])
            if ains.any():
                aspec = pp.read_pixels(cube_path, ar[ains], ac[ains])
                for rid, s in zip(mv.row_id.values[ains], aspec):
                    attr_spec[rid] = s

        dt = time.time() - t0
        cube_info.append(dict(scid=scid, cube_file=cube_path.name, epsg=epsg, n_rows=len(sub),
                              n_outside=int((~inside).sum()), wl_max_diff_nm=wl_diff, seconds=round(dt, 2)))
        elapsed = time.time() - t_start
        log.info(f"[{k}/{len(scids)}] {scid} EPSG:{epsg} rows={len(sub)} outside={int((~inside).sum())} "
                 f"moved={len(mv)} {dt:.1f}s  (elapsed {elapsed/60:.1f} min, "
                 f"ETA {elapsed/k*(len(scids)-k)/60:.1f} min)")

    tag = f"_limit{limit}" if limit else ""
    info = pd.DataFrame(rows_info, columns=["row_id", "cube_file", "cube_epsg", "pixel_row", "pixel_col", "inside"])
    info.to_csv(CACHE_DIR / f"extract_rows{tag}.csv", index=False)
    pd.DataFrame(cube_info).to_csv(CACHE_DIR / f"extract_cubes{tag}.csv", index=False)
    np.savez(CACHE_DIR / f"extract_spectra{tag}.npz",
             wavelengths=ref_wl,
             geo_ids=np.array(sorted(geo_spec), dtype=np.int64),
             geo=np.array([geo_spec[i] for i in sorted(geo_spec)], dtype=np.float32).reshape(-1, n_src),
             attr_ids=np.array(sorted(attr_spec), dtype=np.int64),
             attr=np.array([attr_spec[i] for i in sorted(attr_spec)], dtype=np.float32).reshape(-1, n_src))
    log.info(f"done: {len(scids)} cubes in {(time.time()-t_start)/60:.1f} min; geo spectra={len(geo_spec)}, "
             f"attr spectra={len(attr_spec)}; max wavelength diff across cubes="
             f"{pd.DataFrame(cube_info).wl_max_diff_nm.max()}")


# ── Stage 2: finalize ──────────────────────────────────────────────────────────────────
def finalize():
    setup_logging("build_training_table_v01_finalize.log")
    for p in (OUT_TABLE, OUT_META, ATTRXY_TABLE, MOVED_POINTS_TABLE, pp.CANONICAL_BANDS_PATH):
        if p.exists():
            raise FileExistsError(f"{p} exists; bump the version instead of overwriting")
    pts = load_points()
    info = pd.read_csv(CACHE_DIR / "extract_rows.csv")
    cubes = pd.read_csv(CACHE_DIR / "extract_cubes.csv")
    z = np.load(CACHE_DIR / "extract_spectra.npz")
    wl, geo_ids, geo = z["wavelengths"], z["geo_ids"], z["geo"]
    if cubes.wl_max_diff_nm.max() > pp.WAVELENGTH_TOL_NM:
        raise ValueError("cube wavelength grids differ by more than the tolerance; table columns would be ambiguous")
    labels = [pp.band_label(w) for w in wl]

    # Canonical bands: windows, then variance filter on rows that are not void/partial nodata.
    win_keep = pp.window_keep_mask(wl)
    _, st_win, _ = pp.preprocess_spectra(geo, wl, wl[win_keep])
    usable = ~np.isin(st_win, [pp.STATUS_VOID, pp.STATUS_PARTIAL_NODATA])
    var_keep_sub, std = pp.variance_filter(geo[usable][:, win_keep])
    order = np.argsort(std)
    log.info(f"window filter: {len(wl)} -> {int(win_keep.sum())} bands; variance computed on {int(usable.sum())} rows")
    log.info("15 smallest per-band std (window-kept bands): " + ", ".join(
        f"{wl[win_keep][i]:.2f}nm={std[i]:.3g}" for i in order[:15]))
    grey = (std >= pp.VARIANCE_STD_THRESHOLD) & (std < 1e-3)
    if grey.any():
        log.warning(f"STOP: {int(grey.sum())} bands have std in [1e-6, 1e-3): "
                    f"{[round(float(w), 2) for w in wl[win_keep][grey]]}. Threshold needs a decision; nothing written.")
        return
    canonical = wl[win_keep][var_keep_sub]
    dropped_var = wl[win_keep][~var_keep_sub]
    log.info(f"variance filter (std < {pp.VARIANCE_STD_THRESHOLD}): dropped {len(dropped_var)} bands {list(np.round(dropped_var, 2))}")
    pp.save_canonical_wavelengths(canonical, {
        "drop_windows_nm": pp.DROP_WINDOWS_NM,
        "variance_std_threshold": pp.VARIANCE_STD_THRESHOLD,
        "n_source_bands": int(len(wl)),
        "dropped_by_window_nm": [float(w) for w in wl[~win_keep]],
        "dropped_by_variance_nm": [float(w) for w in dropped_var],
        "variance_rows": int(usable.sum()),
        "source": str(OUT_TABLE.name),
    })
    log.info(f"canonical bands: {len(canonical)} -> {pp.CANONICAL_BANDS_PATH}")

    # Final statuses on the canonical bands.
    X, status, negf = pp.preprocess_spectra(geo, wl, canonical)
    st = pd.DataFrame({"row_id": geo_ids, "status": status, "neg_fraction": negf})
    tbl = pts.merge(info, on="row_id", how="left").merge(st, on="row_id", how="left")
    tbl.loc[tbl.scid.isna(), "status"] = pp.STATUS_NO_CUBE
    tbl.loc[tbl.inside.eq(False), "status"] = pp.STATUS_OUT_OF_EXTENT
    assert tbl.status.notna().all()

    spec = pd.DataFrame(np.nan, index=tbl.index, columns=labels, dtype=np.float64)
    pos = pd.Series(tbl.index, index=tbl.row_id)
    spec.iloc[pos.loc[geo_ids].values] = geo.astype(np.float64)
    out = pd.concat([tbl[["row_id", "TARGET_FID", "scid", "cube_file", "JOIN_FID"]],
                     tbl.Class.rename("class_code"), tbl.class_id.astype(int),
                     tbl.Note.rename("note"), tbl[["moved_point", "easting", "northing", "cube_epsg",
                                                   "pixel_row", "pixel_col", "status", "neg_fraction"]],
                     spec], axis=1)
    out.to_csv(OUT_TABLE, index=False, float_format="%.9g")
    log.info(f"wrote {OUT_TABLE} {out.shape}")

    # Diagnostics: old-location spectra for moved rows; moved points > 30 m for imagery check.
    a_ids, a = z["attr_ids"], z["attr"]
    attr = pd.DataFrame(a.astype(np.float64), columns=labels)
    attr.insert(0, "row_id", a_ids)
    attr = pts[["row_id", "TARGET_FID", "scid", "Class", "attr_x", "attr_y"]].merge(attr, on="row_id")
    attr.to_csv(ATTRXY_TABLE, index=False, float_format="%.9g")
    mp = (pts[pts.moved_dist_m > MOVED_REPORT_M].drop_duplicates("TARGET_FID")
          [["TARGET_FID", "Class", "Note", "attr_x", "attr_y", "easting", "northing", "moved_dist_m"]]
          .rename(columns={"attr_x": "old_x", "attr_y": "old_y", "easting": "new_x", "northing": "new_y"})
          .sort_values("moved_dist_m", ascending=False))
    mp.to_csv(MOVED_POINTS_TABLE, index=False, float_format="%.2f")
    log.info(f"wrote {ATTRXY_TABLE.name} ({len(attr)} rows), {MOVED_POINTS_TABLE.name} ({len(mp)} points > {MOVED_REPORT_M} m)")

    meta = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "script": "Extraction_code/build_training_table_v01.py",
        "shapefile": str(SHAPEFILE), "shapefile_md5": {e: md5(SHAPEFILE.with_suffix(e)) for e in (".shp", ".dbf")},
        "coordinate_crs": pp.SAMPLE_CRS,
        "coordinates": "easting/northing = shapefile point geometry (NOT the X/Y attribute fields)",
        "cube_folder": str(CUBE_FOLDER),
        "cube_epsg_counts": {str(k): int(v) for k, v in cubes.epsg.value_counts().items()},
        "pixel_lookup": "common.preprocessing.point_to_pixel (pixel containing the point, after reprojection to cube CRS)",
        "spectra": "all source bands, raw float32 as stored in the cube, unclipped; apply common.preprocessing at use time",
        "canonical_bands": str(pp.CANONICAL_BANDS_PATH.relative_to(REPO)),
        "status_counts": {k: int(v) for k, v in out.status.value_counts().items()},
    }
    OUT_META.write_text(json.dumps(meta, indent=2))
    log.info("status x class:\n" + pd.crosstab(out.status, out.class_code, margins=True).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["extract", "finalize"])
    ap.add_argument("--limit", type=int, default=None, help="extract only the first N cubes (timing)")
    a = ap.parse_args()
    extract(a.limit) if a.stage == "extract" else finalize()
