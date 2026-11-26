"""Training table v05 (Phase 2a, "table v04 with the VHR review" in the phase prompt; v04 was already
used for the control_12 excl4/excl5 tables). Run in base_geo:
    python build_training_table_v05.py | tee <work_dir>/build_training_table_v05_output.txt

Input: the VHR-reviewed sample shapefile (vhr_v02). All original fields are unchanged; geometry differs from
the v01-v03 source shapefile only for the 4 points moved in ArcGIS (496, 506, 522, 523; see
Pipeline_continuity_tests/Phase2/compare_shapefiles_vhr_v01_output.txt).

What changes vs v03:
  - Moved points: pixel lookup redone at the new geometry (common.preprocessing, same as v01) in the cubes
    whose grid contains the point and whose pixel is not void (moved_points_membership_v01_output.txt).
    Rows of (point, cube) pairs that still hold keep their row_id and get the new pixel. A pair that no longer
    holds (496 x ang20231110t073153_008, row 962) is KEPT, with status out_of_extent and no spectrum. A new
    pair (496 x ang20231110t074442_006) is appended as row_id 6319. Column join_source marks these rows.
  - Every other row comes from the v01 extraction cache (no cube re-read) and is asserted bit-identical to v03.
  - VHR review: vhr_use == 'exclude' -> status excluded_sample, exclusion_reason = vhr_reason. Precedence:
    no_cube / out_of_extent / excluded_cube > excluded_sample > void > partial_nodata > high_rule > neg_rule.
    The status without the sample exclusion is kept in spectral_status. vhr_rev / vhr_conf / vhr_note /
    vhr_use are carried. vhr_conf is not used for anything. No row is deleted.
  - Spectral preprocessing unchanged (PREPROCESSING_VERSION v03, canonical_bands_v03); the build stops if the
    v03 canonical-band rule, re-run on the v05 rows, would give a different band list.
"""
import hashlib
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
from common import config as C  # noqa: E402
import build_training_table_v01 as v01  # noqa: E402  (constants + helpers only; nothing runs on import)

SHAPEFILE = C.path("sample_points_vhr")
OUT_TABLE = v01.OUT_DIR / "training_table_v05_20261118.csv"
OUT_META = v01.OUT_DIR / "training_table_v05_20261118_meta.json"
V03_TABLE = v01.OUT_DIR / "training_table_v03_20261109.csv"
CLASS_ORDER = ["P", "E", "A", "IF", "FB", "RV"]
CUBE_LEVEL = {pp.STATUS_NO_CUBE, pp.STATUS_OUT_OF_EXTENT, pp.STATUS_EXCLUDED_CUBE}
VHR_CARRY = ["vhr_rev", "vhr_conf", "vhr_note", "vhr_use"]
EXPECTED_MOVED = [496, 506, 522, 523]


def md5(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def load_points(path):
    """As build_training_table_v01.load_points, for `path`."""
    import geopandas as gpd
    gdf = gpd.read_file(path)
    if gdf.crs.to_epsg() != 32734:
        raise ValueError(f"unexpected shapefile CRS {gdf.crs}")
    df = pd.DataFrame(gdf.drop(columns="geometry"))
    df["easting"] = gdf.geometry.x.values
    df["northing"] = gdf.geometry.y.values
    df["attr_x"] = df["X"].astype(str).str.replace(",", ".").astype(float)
    df["attr_y"] = df["Y"].astype(str).str.replace(",", ".").astype(float)
    df["moved_dist_m"] = np.hypot(df.easting - df.attr_x, df.northing - df.attr_y)
    df["moved_point"] = df.moved_dist_m > v01.MOVED_THRESHOLD_M
    df["row_id"] = np.arange(len(df))
    return df


def relookup(pts_moved, cubes):
    """(TARGET_FID, scid) membership at the new geometry over all cubes: inside the grid and not void."""
    from pyproj import CRS
    first = pts_moved.drop_duplicates("TARGET_FID")
    hits = []
    for cp in cubes:
        g = pp.cube_grid(cp)
        x, y = pp.reproject_points(first.easting, first.northing, pp.SAMPLE_CRS, g["crs_wkt"])
        r, c, ins = pp.point_to_pixel(x, y, g["easting"], g["northing"])
        if not ins.any():
            continue
        spec = pp.read_pixels(cp, r[ins], c[ins])
        for tf, rr, cc, s in zip(first.TARGET_FID.values[ins], r[ins], c[ins], spec):
            hits.append(dict(TARGET_FID=int(tf), scid=cp.stem.split("_L2A")[0], cube_file=cp.name,
                             cube_epsg=CRS.from_wkt(g["crs_wkt"]).to_epsg(), pixel_row=int(rr), pixel_col=int(cc),
                             void=bool((s == pp.VOID_VALUE).all()), spectrum=s))
    return pd.DataFrame(hits)


def main():
    pd.set_option("display.width", 250)
    assert pp.PREPROCESSING_VERSION == "v03", pp.PREPROCESSING_VERSION
    for p in (OUT_TABLE, OUT_META):
        if p.exists():
            raise FileExistsError(f"{p} exists; bump the version instead of overwriting")

    # ── Points: VHR shapefile vs the v01-v03 source shapefile ───────────────────────────────
    pts = load_points(SHAPEFILE)
    old = load_points(v01.SHAPEFILE)
    same_cols = [c for c in old.columns if c not in ("easting", "northing", "moved_dist_m", "moved_point")]
    assert (pts[same_cols].fillna(-1).astype(str).values == old[same_cols].fillna(-1).astype(str).values).all(), \
        "original fields differ from the v03 source shapefile"
    geo_moved = (pts.easting.values != old.easting.values) | (pts.northing.values != old.northing.values)
    moved_tf = sorted(pts.TARGET_FID[geo_moved].unique())
    assert moved_tf == EXPECTED_MOVED, moved_tf
    assert not (pts.TARGET_FID.isin(moved_tf) & ~geo_moved).any(), "a moved point has an unmoved row"
    moved_rows = pts.row_id[geo_moved].tolist()
    print(f"shapefile {SHAPEFILE.name}: {len(pts)} rows, {pts.TARGET_FID.nunique()} points; moved points {moved_tf} "
          f"(rows {moved_rows})")

    # ── Extraction cache (v01; identical to what v03 used) ─────────────────────────────────
    info = pd.read_csv(v01.CACHE_DIR / "extract_rows.csv")
    z = np.load(v01.CACHE_DIR / "extract_spectra.npz")
    wl, geo_ids, geo = z["wavelengths"], z["geo_ids"], z["geo"]
    spec_of = {int(r): s for r, s in zip(geo_ids, geo)}
    assert len(info) == pts.scid.notna().sum()

    # ── Moved points: re-lookup at the new geometry ─────────────────────────────────────────
    cubes = sorted(v01.CUBE_FOLDER.glob("*.nc"))
    hits = relookup(pts[pts.TARGET_FID.isin(moved_tf)], cubes)
    members = hits[~hits.void]
    print(f"\nre-lookup over {len(cubes)} cubes: grid hits {len(hits)}, members (not void) {len(members)}")
    print(hits.drop(columns="spectrum").to_string(index=False))

    info = info.set_index("row_id")
    pts["join_source"] = "shapefile_join"
    new_rows = []
    for tf in moved_tf:
        rows = pts[pts.TARGET_FID == tf]
        m = members[members.TARGET_FID == tf].set_index("scid")
        for _, r in rows.iterrows():
            rid = int(r.row_id)
            pts.loc[rid, "join_source"] = "relookup_v05"
            if r.scid in m.index:      # pair still holds: new pixel, new spectrum
                h = m.loc[r.scid]
                assert h.cube_file == info.loc[rid, "cube_file"]
                info.loc[rid, ["pixel_row", "pixel_col", "inside"]] = [h.pixel_row, h.pixel_col, True]
                spec_of[rid] = h.spectrum
            else:                      # pair no longer holds: keep the row, out_of_extent, no spectrum
                gp = next(c for c in cubes if c.name == info.loc[rid, "cube_file"])
                g = pp.cube_grid(gp)
                x, y = pp.reproject_points([r.easting], [r.northing], pp.SAMPLE_CRS, g["crs_wkt"])
                rr, cc, ins = pp.point_to_pixel(x, y, g["easting"], g["northing"])
                assert not ins[0], f"row {rid}: expected outside {gp.name}"
                info.loc[rid, ["pixel_row", "pixel_col", "inside"]] = [int(rr[0]), int(cc[0]), False]
                spec_of.pop(rid, None)
        for scid in sorted(set(m.index) - set(rows.scid)):   # new pair: append
            h = m.loc[scid]
            nr = rows.iloc[0].copy()
            nr["row_id"] = len(pts) + len(new_rows)
            nr["scid"] = scid
            jf = pts.JOIN_FID[pts.scid == scid].unique()
            jc = pts.Join_Count[pts.scid == scid].unique()
            nr["JOIN_FID"] = jf[0] if len(jf) == 1 else np.nan
            nr["Join_Count"] = jc[0] if len(jc) == 1 else np.nan
            nr["join_source"] = "relookup_v05"
            new_rows.append(nr)
            info.loc[int(nr.row_id)] = [h.cube_file, h.cube_epsg, h.pixel_row, h.pixel_col, True]
            spec_of[int(nr.row_id)] = h.spectrum
            print(f"appended row_id {int(nr.row_id)}: TARGET_FID {tf} x {scid} (JOIN_FID from other rows of that scid: {list(jf)})")
    if new_rows:
        pts = pd.concat([pts, pd.DataFrame(new_rows)], ignore_index=True)
    info = info.reset_index()
    info["inside"] = info.inside.astype(bool)

    # ── Canonical bands: re-run the v03 rule on the v05 rows; must give canonical_bands_v03 ─────
    ids = np.array(sorted(spec_of), dtype=np.int64)
    G = np.array([spec_of[i] for i in ids], dtype=np.float32)
    cube_of = info.set_index("row_id").cube_file
    excluded_cube = np.array([pp.excluded_cube_reason(cube_of[r]) is not None for r in ids])
    canonical = pp.load_canonical_wavelengths()
    win_keep = pp.window_keep_mask(wl)
    _, st_win, _ = pp.preprocess_spectra(G, wl, wl[win_keep])
    usable = ~np.isin(st_win, [pp.STATUS_VOID, pp.STATUS_PARTIAL_NODATA, pp.STATUS_HIGH_RULE]) & ~excluded_cube
    var_keep, std = pp.variance_filter(G[usable][:, win_keep])
    rule_bands = wl[win_keep][var_keep]
    assert len(rule_bands) == len(canonical) and np.array_equal(rule_bands, canonical), "v03 band rule gives a different band list"
    print(f"\ncanonical bands: v03 rule on v05 rows ({int(usable.sum())} rows) -> {len(rule_bands)} bands, identical to "
          f"{pp.CANONICAL_BANDS_PATH.name}; min std {std.min():.4g}")

    # ── Statuses ────────────────────────────────────────────────────────────────────────────
    X, status, negf = pp.preprocess_spectra(G, wl, canonical)
    status[excluded_cube] = pp.STATUS_EXCLUDED_CUBE
    st = pd.DataFrame({"row_id": ids, "status": status, "neg_fraction": negf, "max_value": X.max(axis=1)})
    tbl = pts.merge(info, on="row_id", how="left").merge(st, on="row_id", how="left")
    tbl.loc[tbl.scid.isna(), "status"] = pp.STATUS_NO_CUBE
    tbl.loc[tbl.inside.eq(False), "status"] = pp.STATUS_OUT_OF_EXTENT
    assert tbl.status.notna().all() and tbl.row_id.is_unique and (tbl.row_id.values == np.arange(len(tbl))).all()
    tbl["spectral_status"] = tbl.status
    tbl["exclusion_reason"] = np.where(tbl.vhr_use == "exclude", tbl.vhr_reason, None)
    assert tbl.vhr_use.isin(["keep", "exclude"]).all() and tbl.vhr_reason.notna().eq(tbl.vhr_use == "exclude").all()
    hit = tbl.exclusion_reason.notna() & ~tbl.status.isin(CUBE_LEVEL)
    tbl.loc[hit, "status"] = pp.STATUS_EXCLUDED_SAMPLE

    # variance check on the rows that stay ok (as the v04 build did)
    okm = (tbl.status == pp.STATUS_OK).values
    pos = pd.Series(np.arange(len(ids)), index=ids)
    keep_ok, std_ok = pp.variance_filter(X[pos.loc[tbl.row_id[okm]].values])
    assert keep_ok.all() and (std_ok >= 1e-3).all(), "variance filter on the v05 ok rows would drop a band"
    print(f"variance check on v05 ok rows ({int(okm.sum())}): all {len(canonical)} bands kept, min std {std_ok.min():.4g}")

    # ── Write ───────────────────────────────────────────────────────────────────────────────
    labels = [pp.band_label(w) for w in wl]
    spec = pd.DataFrame(np.nan, index=tbl.index, columns=labels, dtype=np.float64)
    tpos = pd.Series(tbl.index, index=tbl.row_id)
    spec.iloc[tpos.loc[ids].values] = G.astype(np.float64)
    out = pd.concat([tbl[["row_id", "TARGET_FID", "scid", "cube_file", "JOIN_FID"]],
                     tbl.Class.rename("class_code"), tbl.class_id.astype(int),
                     tbl.Note.rename("note"), tbl[["moved_point", "easting", "northing", "cube_epsg",
                                                   "pixel_row", "pixel_col", "status", "neg_fraction", "max_value",
                                                   "spectral_status", "exclusion_reason", "join_source"] + VHR_CARRY],
                     spec], axis=1)
    out.to_csv(OUT_TABLE, index=False, float_format="%.9g")
    print(f"\nwrote {OUT_TABLE} {out.shape}")

    # ── Assert: every unchanged row is bit-identical to v03 (both read back from CSV) ──────────
    v3 = pd.read_csv(V03_TABLE, low_memory=False).set_index("row_id")
    v5 = pd.read_csv(OUT_TABLE, low_memory=False).set_index("row_id")
    changed_ids = set(tbl.row_id[tbl.join_source == "relookup_v05"])
    same = [r for r in v3.index if r not in changed_ids]
    a, b = v3.loc[same], v5.loc[same]
    band_cols = [c for c in v3.columns if c in labels]
    assert band_cols == labels and list(v5.columns[-len(labels):]) == labels
    assert np.array_equal(a[band_cols].values, b[band_cols].values, equal_nan=True), "spectra differ from v03"
    for c in [c for c in v3.columns if c not in band_cols and c != "status"]:
        x, y = a[c], b[c]
        assert ((x == y) | (x.isna() & y.isna())).all(), f"column {c} differs from v03"
    assert (a.status.values == b.spectral_status.values).all(), "spectral_status differs from v03 status"
    print(f"bit-identity vs v03: {len(same)} unchanged rows x ({len(band_cols)} bands + "
          f"{len(v3.columns) - len(band_cols)} other columns) identical (spectra, pixel, cube, neg_fraction, max_value, "
          f"spectral_status == v03 status); rows not compared (moved points): {sorted(changed_ids)}")

    # ── Report: counts (Step 4) ──────────────────────────────────────────────────────────────
    print("\nstatus x class (v05):")
    print(pd.crosstab(out.status, out.class_code, margins=True).reindex(columns=CLASS_ORDER + ["All"]).to_string())
    ex = out[out.status == pp.STATUS_EXCLUDED_SAMPLE]
    print("\nexcluded_sample by class, reason and underlying spectral status:")
    print(ex.groupby(["class_code", "exclusion_reason", "spectral_status"]).agg(rows=("row_id", "size"),
                                                                             points=("TARGET_FID", "nunique")).to_string())
    print("\nexcluded_sample by class and reason (rows / points):")
    print(ex.groupby(["class_code", "exclusion_reason"]).agg(rows=("row_id", "size"), points=("TARGET_FID", "nunique")).to_string())
    flagged_not_sample = out[(out.vhr_use == "exclude") & (out.status != pp.STATUS_EXCLUDED_SAMPLE)]
    print(f"vhr_use == exclude rows keeping a cube-level status: {len(flagged_not_sample)} "
          f"{flagged_not_sample.status.value_counts().to_dict()}")

    v3s = v3.status
    v5s = v5.status
    common = v3s.index
    tr = pd.crosstab(v3s.loc[common], v5s.loc[common], rownames=["v03"], colnames=["v05"])
    print("\nstatus transitions v03 -> v05 (rows present in both):")
    print(tr.to_string())
    print(f"rows only in v05: {sorted(set(v5.index) - set(v3.index))} status {v5s.loc[sorted(set(v5.index) - set(v3.index))].tolist()}")
    v3ok, v5ok = v3[v3s == pp.STATUS_OK], v5[v5s == pp.STATUS_OK]
    summ = pd.DataFrame({
        "v03 ok rows": v3ok.class_code.value_counts(), "v05 ok rows": v5ok.class_code.value_counts(),
        "v03 ok points": v3ok.groupby("class_code").TARGET_FID.nunique(), "v05 ok points": v5ok.groupby("class_code").TARGET_FID.nunique(),
    }).reindex(CLASS_ORDER).fillna(0).astype(int)
    summ["Δ rows"] = summ["v05 ok rows"] - summ["v03 ok rows"]
    summ["Δ points"] = summ["v05 ok points"] - summ["v03 ok points"]
    summ.loc["All"] = [len(v3ok), len(v5ok), v3ok.TARGET_FID.nunique(), v5ok.TARGET_FID.nunique(),
                       len(v5ok) - len(v3ok), v5ok.TARGET_FID.nunique() - v3ok.TARGET_FID.nunique()]
    print("\nok rows / points per class, v03 -> v05:")
    print(summ.to_string())
    lost = sorted(set(v3ok.index) - set(v5ok.index))
    gained = sorted(set(v5ok.index) - set(v3ok.index))
    lost_by = v3.loc[lost].assign(v05=v5s.loc[lost].values).groupby(["class_code", "v05"]).agg(
        rows=("TARGET_FID", "size"), points=("TARGET_FID", "nunique"))
    print(f"\nv03 ok rows no longer ok: {len(lost)}\n{lost_by.to_string()}")
    print(f"rows ok in v05 but not in v03: {gained}")

    mv = out[out.join_source == "relookup_v05"]
    v3m = v3.reindex(mv.row_id)
    print("\nmoved-point rows, v03 -> v05:")
    print(pd.DataFrame({"row_id": mv.row_id.values, "TARGET_FID": mv.TARGET_FID.values, "scid": mv.scid.values,
                        "v03 pixel": [f"{int(r)},{int(c)}" if pd.notna(r) else "-" for r, c in zip(v3m.pixel_row, v3m.pixel_col)],
                        "v05 pixel": [f"{int(r)},{int(c)}" for r, c in zip(mv.pixel_row, mv.pixel_col)],
                        "v03 status": v3m.status.fillna("(no row)").values, "v05 status": mv.status.values,
                        "max|Δ| refl": [float(np.nanmax(np.abs(v5.loc[r, band_cols].values.astype(float) - v3.loc[r, band_cols].values.astype(float))))
                                        if r in v3.index and v5.loc[r, band_cols].notna().any() and v3.loc[r, band_cols].notna().any() else np.nan
                                        for r in mv.row_id]}).to_string(index=False))

    meta = json.loads(v01.OUT_META.read_text())
    meta.update({
        "created": datetime.now().isoformat(timespec="seconds"),
        "script": "Extraction_code/build_training_table_v05.py",
        "table_version": "v05",
        "table_version_note": "phase prompt 2a calls this 'training_table_v04'; v04 was already used for the control_12 excl4/excl5 tables",
        "shapefile": str(SHAPEFILE), "shapefile_md5": {e: md5(SHAPEFILE.with_suffix(e)) for e in (".shp", ".dbf", ".shx", ".prj")},
        "previous_shapefile": str(v01.SHAPEFILE), "previous_shapefile_md5": {e: md5(v01.SHAPEFILE.with_suffix(e)) for e in (".shp", ".dbf")},
        "derived_from": f"{v01.OUT_TABLE.name} extraction cache ({v01.CACHE_DIR.name}/extract_*) for all rows except the moved points",
        "v03_table": V03_TABLE.name, "v03_table_md5": md5(V03_TABLE),
        "bit_identical_to_v03": f"asserted for {len(same)} rows (all rows except the moved points' rows)",
        "moved_points": {
            "TARGET_FID": [int(t) for t in moved_tf],
            "rule": "re-lookup at the new geometry over all cubes in cube_folder with common.preprocessing.point_to_pixel; "
                    "member = pixel inside the grid and not void (all bands -9999)",
            "rows": mv[["row_id", "TARGET_FID", "scid", "pixel_row", "pixel_col", "status"]].to_dict("records"),
            "note": "shapefile join fields (Join_Count, JOIN_FID, scid) describe the old positions; join_source = relookup_v05 marks the rows redone here",
        },
        "preprocessing_version": pp.PREPROCESSING_VERSION,
        "canonical_bands": str(pp.CANONICAL_BANDS_PATH.relative_to(REPO)),
        "excluded_cubes": pp.EXCLUDED_CUBES,
        "sample_exclusion": "vhr_use == 'exclude' (only signal; vhr_conf not used); reason = vhr_reason",
        "status_precedence": "no_cube/out_of_extent/excluded_cube > excluded_sample > void > partial_nodata > high_rule > neg_rule",
        "status_counts": {k: int(v) for k, v in out.status.value_counts().items()},
        "excluded_sample": {"rows": int(len(ex)), "points": int(ex.TARGET_FID.nunique()),
                            "by_reason": {r: {"rows": int(len(g)), "points": int(g.TARGET_FID.nunique())}
                                          for r, g in ex.groupby("exclusion_reason")}},
    })
    OUT_META.write_text(json.dumps(meta, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    print(f"\nwrote {OUT_META.name}")


if __name__ == "__main__":
    main()
