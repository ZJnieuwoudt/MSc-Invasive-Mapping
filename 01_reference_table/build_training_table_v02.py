"""Training table v02: v01 extraction + the high-value pixel rule (Phase 2, Task 1 decision D1).

Reuses the v01 extraction cache (same pixels, same raw spectra); no cube is re-read.
Changes vs v01:
  - preprocessing v02: any canonical band > HIGH_VALUE_MAX (1.0) -> status 'high_rule'
  - variance filter computed on rows that are not void / partial_nodata / high_rule
  - canonical_bands_v02.json records the pixel-rule thresholds
The moved-point list and old-location spectra are unchanged; see the v01 outputs.
Run in base_geo:  python build_training_table_v02.py
"""
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "01_reference_table"))
from common import preprocessing as pp  # noqa: E402
import build_training_table_v01 as v01  # noqa: E402

OUT_TABLE = v01.OUT_DIR / "training_table_v02_20261109.csv"
OUT_META = v01.OUT_DIR / "training_table_v02_20261109_meta.json"
log = v01.log


def main():
    assert pp.PREPROCESSING_VERSION == "v02", pp.PREPROCESSING_VERSION
    v01.setup_logging("build_training_table_v02.log")
    for p in (OUT_TABLE, OUT_META, pp.CANONICAL_BANDS_PATH):
        if p.exists():
            raise FileExistsError(f"{p} exists; bump the version instead of overwriting")
    pts = v01.load_points()
    info = pd.read_csv(v01.CACHE_DIR / "extract_rows.csv")
    cubes = pd.read_csv(v01.CACHE_DIR / "extract_cubes.csv")
    z = np.load(v01.CACHE_DIR / "extract_spectra.npz")
    wl, geo_ids, geo = z["wavelengths"], z["geo_ids"], z["geo"]
    labels = [pp.band_label(w) for w in wl]

    win_keep = pp.window_keep_mask(wl)
    _, st_win, _ = pp.preprocess_spectra(geo, wl, wl[win_keep])
    usable = ~np.isin(st_win, [pp.STATUS_VOID, pp.STATUS_PARTIAL_NODATA, pp.STATUS_HIGH_RULE])
    var_keep_sub, std = pp.variance_filter(geo[usable][:, win_keep])
    order = np.argsort(std)
    log.info(f"window filter: {len(wl)} -> {int(win_keep.sum())} bands; variance on {int(usable.sum())} rows")
    log.info("15 smallest per-band std: " + ", ".join(f"{wl[win_keep][i]:.2f}nm={std[i]:.3g}" for i in order[:15]))
    grey = (std >= pp.VARIANCE_STD_THRESHOLD) & (std < 1e-3)
    if grey.any():
        log.warning(f"STOP: {int(grey.sum())} bands have std in [1e-6, 1e-3); nothing written.")
        return
    canonical = wl[win_keep][var_keep_sub]
    dropped_var = wl[win_keep][~var_keep_sub]
    pp.save_canonical_wavelengths(canonical, {
        "preprocessing_version": pp.PREPROCESSING_VERSION,
        "drop_windows_nm": pp.DROP_WINDOWS_NM,
        "variance_std_threshold": pp.VARIANCE_STD_THRESHOLD,
        "pixel_rules": {"neg_fraction_max": pp.NEG_FRACTION_MAX, "high_value_max": pp.HIGH_VALUE_MAX,
                        "precedence": "void > partial_nodata > high_rule > neg_rule"},
        "n_source_bands": int(len(wl)),
        "dropped_by_window_nm": [float(w) for w in wl[~win_keep]],
        "dropped_by_variance_nm": [float(w) for w in dropped_var],
        "variance_rows": int(usable.sum()),
        "source": OUT_TABLE.name,
    })
    log.info(f"canonical bands: {len(canonical)} (variance-dropped {len(dropped_var)}) -> {pp.CANONICAL_BANDS_PATH.name}")

    X, status, negf = pp.preprocess_spectra(geo, wl, canonical)
    st = pd.DataFrame({"row_id": geo_ids, "status": status, "neg_fraction": negf, "max_value": X.max(axis=1)})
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
                                                   "pixel_row", "pixel_col", "status", "neg_fraction", "max_value"]],
                     spec], axis=1)
    out.to_csv(OUT_TABLE, index=False, float_format="%.9g")
    log.info(f"wrote {OUT_TABLE} {out.shape}")

    meta = json.loads(v01.OUT_META.read_text())
    meta.update({
        "created": datetime.now().isoformat(timespec="seconds"),
        "script": "Extraction_code/build_training_table_v02.py",
        "preprocessing_version": pp.PREPROCESSING_VERSION,
        "derived_from": f"{v01.OUT_TABLE.name} extraction cache (identical pixels and raw spectra)",
        "canonical_bands": str(pp.CANONICAL_BANDS_PATH.relative_to(REPO)),
        "status_counts": {k: int(v) for k, v in out.status.value_counts().items()},
    })
    OUT_META.write_text(json.dumps(meta, indent=2))
    log.info("status x class:\n" + pd.crosstab(out.status, out.class_code, margins=True).to_string())
    v1 = pd.read_csv(v01.OUT_TABLE, usecols=["row_id", "status"]).set_index("row_id").status
    ch = out.set_index("row_id").status
    moved = ch[ch != v1.loc[ch.index]]
    log.info(f"rows whose status changed v01 -> v02: {len(moved)}\n" +
             out.set_index("row_id").loc[moved.index, ["TARGET_FID", "scid", "class_code", "status", "max_value"]].to_string())


if __name__ == "__main__":
    main()
