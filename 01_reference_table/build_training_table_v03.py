"""Training table v03: v02 + cube-level exclusion (Phase 2, decision before 2c).

Reuses the v01 extraction cache (same pixels, same raw spectra); no cube is re-read.
Changes vs v02:
  - rows from cubes in preprocessing.EXCLUDED_CUBES -> status 'excluded_cube'
    (takes precedence over every spectral status)
  - variance filter computed on rows that are not void / partial_nodata / high_rule / excluded_cube
  - canonical_bands_v03.json records the excluded cubes and their reasons
Run in base_geo:  python build_training_table_v03.py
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

OUT_TABLE = v01.OUT_DIR / "training_table_v03_20261109.csv"
OUT_META = v01.OUT_DIR / "training_table_v03_20261109_meta.json"
PREV_TABLE = v01.OUT_DIR / "training_table_v02_20261109.csv"
log = v01.log


def main():
    assert pp.PREPROCESSING_VERSION == "v03", pp.PREPROCESSING_VERSION
    v01.setup_logging("build_training_table_v03.log")
    for p in (OUT_TABLE, OUT_META, pp.CANONICAL_BANDS_PATH):
        if p.exists():
            raise FileExistsError(f"{p} exists; bump the version instead of overwriting")
    pts = v01.load_points()
    info = pd.read_csv(v01.CACHE_DIR / "extract_rows.csv")
    z = np.load(v01.CACHE_DIR / "extract_spectra.npz")
    wl, geo_ids, geo = z["wavelengths"], z["geo_ids"], z["geo"]
    labels = [pp.band_label(w) for w in wl]

    cube_of = info.set_index("row_id").cube_file
    excluded = np.array([pp.excluded_cube_reason(cube_of[r]) is not None for r in geo_ids])
    log.info(f"excluded cubes: {list(pp.EXCLUDED_CUBES)} -> {int(excluded.sum())} rows")

    win_keep = pp.window_keep_mask(wl)
    _, st_win, _ = pp.preprocess_spectra(geo, wl, wl[win_keep])
    usable = ~np.isin(st_win, [pp.STATUS_VOID, pp.STATUS_PARTIAL_NODATA, pp.STATUS_HIGH_RULE]) & ~excluded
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
                        "precedence": "excluded_cube > void > partial_nodata > high_rule > neg_rule"},
        "excluded_cubes": pp.EXCLUDED_CUBES,
        "n_source_bands": int(len(wl)),
        "dropped_by_window_nm": [float(w) for w in wl[~win_keep]],
        "dropped_by_variance_nm": [float(w) for w in dropped_var],
        "variance_rows": int(usable.sum()),
        "source": OUT_TABLE.name,
    })
    log.info(f"canonical bands: {len(canonical)} (variance-dropped {len(dropped_var)}) -> {pp.CANONICAL_BANDS_PATH.name}")

    X, status, negf = pp.preprocess_spectra(geo, wl, canonical)
    status[excluded] = pp.STATUS_EXCLUDED_CUBE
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
        "script": "Extraction_code/build_training_table_v03.py",
        "preprocessing_version": pp.PREPROCESSING_VERSION,
        "derived_from": f"{v01.OUT_TABLE.name} extraction cache (identical pixels and raw spectra)",
        "canonical_bands": str(pp.CANONICAL_BANDS_PATH.relative_to(REPO)),
        "excluded_cubes": pp.EXCLUDED_CUBES,
        "status_counts": {k: int(v) for k, v in out.status.value_counts().items()},
    })
    OUT_META.write_text(json.dumps(meta, indent=2))
    log.info("status x class:\n" + pd.crosstab(out.status, out.class_code, margins=True).to_string())

    prev = pd.read_csv(PREV_TABLE, usecols=["row_id", "status"]).set_index("row_id").status
    cur = out.set_index("row_id")
    changed = cur.status != prev.loc[cur.index]
    log.info("status changes v02 -> v03 (rows):\n" +
             pd.crosstab(prev.loc[cur.index][changed], cur.status[changed], rownames=["v02"], colnames=["v03"]).to_string())
    ok_prev = set(cur.index[prev.loc[cur.index] == pp.STATUS_OK])
    lost = cur.loc[sorted(ok_prev - set(cur.index[cur.status == pp.STATUS_OK]))]
    still = set(cur.TARGET_FID[cur.status == pp.STATUS_OK])
    log.info(f"ok rows lost: {len(lost)} by class {lost.class_code.value_counts().to_dict()}; "
             f"points lost entirely: {int((~lost.TARGET_FID.isin(still)).sum())}; "
             f"ok rows {int((cur.status == pp.STATUS_OK).sum())}, ok points {len(still)}")


if __name__ == "__main__":
    main()
