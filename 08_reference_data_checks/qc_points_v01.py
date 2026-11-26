"""Phase 6 task 1a/1b quick checks (v01): C21 province membership, point clusters (D1b), C7 NN distances.

Env: BioScape_SK_202511.   Usage:  python qc_points_v01.py <out_dir>
Read-only inputs: VHR v02 shapefile (point geometry, EPSG:32734), training_table_v05 (non-spectral columns),
split_metadata_v02.json (fold per row_id), zaf_admin1/2/3 (provinces / districts / local municipalities).
Decisions (user, 2026-11-22): D1 no region field -> 15 km single-linkage clusters; D2 distances in EPSG:32734 with
the scale error reported; D3 C7 = unique points (TARGET_FID), status == ok, training points = ok points of the
training folds of that fit (excluded_sample never trained on).
"""
import json
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from pyproj import Geod, Proj, Transformer
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial import cKDTree

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from common import figstyle_v01 as fs  # noqa: E402
from common import config as C  # noqa: E402

SHP = C.path("sample_points_vhr")
TABLE = C.path("tables_dir") / "training_table_v05_20261118.csv"
SPLIT = C.path("splits_dir") / "split_metadata_v02.json"
ADMIN = C.path("admin_boundaries_dir")
CLUSTER_DIST_M = 15000.0
META_COLS = ["row_id", "TARGET_FID", "scid", "class_code", "class_id", "note", "moved_point", "status",
             "exclusion_reason", "vhr_use"]


def name_col(g):
    for c in g.columns:
        if c.lower() in ("adm1_name", "adm2_name", "adm3_name", "adm4_name", "name", "adm1_en", "adm2_en", "adm3_en"):
            return c
    cands = [c for c in g.columns if "name" in c.lower() and g[c].dtype == object]
    return cands[0]


def main(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    log = []

    def say(*a):
        s = " ".join(str(x) for x in a)
        print(s)
        log.append(s)

    shp = gpd.read_file(SHP)
    assert shp.crs.to_epsg() == 32734, shp.crs
    shp["row_id"] = np.arange(len(shp))
    shp["x"] = shp.geometry.x.astype(np.float64)
    shp["y"] = shp.geometry.y.astype(np.float64)

    hdr = pd.read_csv(TABLE, nrows=0).columns
    tab = pd.read_csv(TABLE, usecols=[c for c in META_COLS if c in hdr], float_precision="round_trip")
    say(f"table rows {len(tab)}, shapefile rows {len(shp)}; table status counts:", tab.status.value_counts().to_dict())
    split = pd.DataFrame(json.load(open(SPLIT))["rows"])[["row_id", "fold"]]
    tab = tab.merge(split, on="row_id", how="left")
    assert tab.loc[tab.status == "ok", "fold"].notna().all()
    assert tab.loc[tab.status != "ok", "fold"].isna().all()

    # geometry per row_id (row_id = shapefile record index; row 6319 is a v05 append that takes its point's geometry)
    geo = shp.set_index("row_id")[["TARGET_FID", "x", "y"]]
    tab = tab.merge(geo[["x", "y"]], left_on="row_id", right_index=True, how="left")
    miss = tab.x.isna()
    if miss.any():
        fid_xy = shp.groupby("TARGET_FID")[["x", "y"]].first()
        tab.loc[miss, ["x", "y"]] = fid_xy.loc[tab.loc[miss, "TARGET_FID"]].to_numpy()
        say(f"rows without a shapefile record (geometry taken from their TARGET_FID): {tab.loc[miss, 'row_id'].tolist()}")

    # ── unique points ────────────────────────────────────────────────────────────────────────────────────────────
    spread = shp.groupby("TARGET_FID").agg(dx=("x", lambda v: v.max() - v.min()), dy=("y", lambda v: v.max() - v.min()))
    say(f"points (TARGET_FID): {len(spread)}; max geometry spread within a TARGET_FID: "
        f"{max(spread.dx.max(), spread.dy.max()):.6f} m")
    pts = shp.groupby("TARGET_FID").agg(x=("x", "first"), y=("y", "first"), cls=("Class", "first"),
                                        join_count=("Join_Count", "max"), note=("Note", "first"),
                                        vhr_use=("vhr_use", lambda v: "exclude" if (v == "exclude").any() else "keep"))
    assert (shp.groupby("TARGET_FID").Class.nunique() == 1).all()
    st = tab.groupby("TARGET_FID").status.agg(lambda v: "|".join(sorted(set(v))))

    def pstat(fid):
        s = st.get(fid)
        if s is None:
            return "no_row"
        ss = set(s.split("|"))
        if "ok" in ss:
            return "ok"
        if "excluded_sample" in ss:
            return "excluded_sample"
        return "other:" + s

    pts["point_status"] = [pstat(f) for f in pts.index]
    pts.loc[pts.join_count == 0, "point_status"] = pts.loc[pts.join_count == 0, "point_status"].replace(
        {"no_row": "no_cube", "other:no_cube": "no_cube"})
    n_rows_ok = tab[tab.status == "ok"].groupby("TARGET_FID").size()
    pts["n_rows_ok"] = n_rows_ok.reindex(pts.index).fillna(0).astype(int)
    pts["n_rows_all"] = tab.groupby("TARGET_FID").size().reindex(pts.index).fillna(0).astype(int)
    fold = tab[tab.status == "ok"].groupby("TARGET_FID").fold.agg(lambda v: sorted(set(v.astype(int))))
    multi = fold[fold.map(len) > 1]
    say(f"points with ok rows in >1 fold: {len(multi)}")
    pts["fold"] = fold.map(lambda v: v[0]).reindex(pts.index)
    say("point_status counts:", pts.point_status.value_counts().to_dict())

    # ── C21: provinces (admin1) + district / local municipality for naming ───────────────────────────────────────
    gp = gpd.GeoDataFrame(pts.reset_index(), geometry=gpd.points_from_xy(pts.x, pts.y), crs=32734)
    for lvl in (1, 2, 3):
        adm = gpd.read_file(ADMIN / f"zaf_admin{lvl}.shp").to_crs(32734)
        nc = name_col(adm)
        if lvl == 1:
            say(f"admin1 CRS (source) / name column: {gpd.read_file(ADMIN / 'zaf_admin1.shp').crs} / {nc}; "
                f"columns {list(adm.columns)}")
        j = gpd.sjoin(gp[["TARGET_FID", "geometry"]], adm[[nc, "geometry"]], how="left", predicate="within")
        j = j.drop_duplicates("TARGET_FID").set_index("TARGET_FID")[nc]
        col = f"admin{lvl}"
        gp[col] = gp.TARGET_FID.map(j)
        miss = gp[col].isna()
        if miss.any():
            nn = gpd.sjoin_nearest(gp.loc[miss, ["TARGET_FID", "geometry"]], adm[[nc, "geometry"]],
                                   how="left", distance_col="d").drop_duplicates("TARGET_FID").set_index("TARGET_FID")
            gp.loc[miss, col] = gp.loc[miss, "TARGET_FID"].map(nn[nc])
            gp.loc[miss, col + "_offshore_m"] = gp.loc[miss, "TARGET_FID"].map(nn["d"])
            say(f"admin{lvl}: {int(miss.sum())} points not inside any polygon -> nearest polygon "
                f"(max {nn['d'].max():.1f} m)")

    # ── D1(b): 15 km single-linkage clusters on all points ───────────────────────────────────────────────────────
    Z = linkage(gp[["x", "y"]].to_numpy(), method="single")
    lab = fcluster(Z, t=CLUSTER_DIST_M, criterion="distance")
    order = pd.Series(gp.x.to_numpy()).groupby(lab).mean().sort_values().index
    remap = {old: i + 1 for i, old in enumerate(order)}
    gp["cluster"] = [f"K{remap[v]:02d}" for v in lab]
    gp.drop(columns="geometry").to_csv(out / "points_v01.csv", index=False)

    tr = Transformer.from_crs(32734, 4326, always_xy=True)
    lon, lat = tr.transform(gp.x.to_numpy(), gp.y.to_numpy())
    gp["lon"], gp["lat"] = lon, lat
    cl = []
    for k, d in gp.groupby("cluster"):
        r = {"cluster": k, "n_points": len(d), "n_ok": int((d.point_status == "ok").sum()),
             "n_excluded_sample": int((d.point_status == "excluded_sample").sum()),
             "n_rows_ok": int(d.n_rows_ok.sum()),
             "x_min": d.x.min(), "x_max": d.x.max(), "y_min": d.y.min(), "y_max": d.y.max(),
             "lon_mean": d.lon.mean(), "lat_mean": d.lat.mean(),
             "extent_km": f"{(d.x.max() - d.x.min()) / 1000:.1f} x {(d.y.max() - d.y.min()) / 1000:.1f}",
             "provinces": "; ".join(f"{a} {n}" for a, n in d.admin1.value_counts().items()),
             "districts": "; ".join(f"{a} {n}" for a, n in d.admin2.value_counts().items()),
             "local_municipalities": "; ".join(f"{a} {n}" for a, n in d.admin3.value_counts().items())}
        for c in "P E A IF FB RV".split():
            r[c] = int((d.cls == c).sum())
        cl.append(r)
    cl = pd.DataFrame(cl)
    cl.to_csv(out / "clusters_v01.csv", index=False)
    say("\nclusters (15 km single linkage):\n" + cl[["cluster", "n_points", "n_ok", "n_excluded_sample", "extent_km",
                                                     "P", "E", "A", "IF", "FB", "RV", "provinces",
                                                     "local_municipalities"]].to_string(index=False))

    # C21 tables
    c21 = gp.groupby(["admin1", "point_status", "cls"]).size().unstack("cls", fill_value=0)
    c21.to_csv(out / "c21_province_status_class_v01.csv")
    c21b = gp.groupby(["admin1", "cluster", "admin3", "point_status"]).size().rename("n_points").reset_index()
    c21b.to_csv(out / "c21_province_cluster_v01.csv", index=False)
    outside = gp[gp.admin1 != "Western Cape"].sort_values(["point_status", "cls", "TARGET_FID"])
    outside[["TARGET_FID", "cls", "point_status", "n_rows_ok", "fold", "cluster", "admin1", "admin3", "note",
             "vhr_use", "x", "y"]].to_csv(out / "c21_outside_western_cape_v01.csv", index=False)
    say("\nC21 points by province x status x class:\n" + c21.to_string())
    for s, d in outside.groupby("point_status"):
        say(f"\nC21 outside Western Cape, {s}: {len(d)} points, TARGET_FIDs: {d.TARGET_FID.tolist()}")
    rows_out = tab[tab.TARGET_FID.isin(outside.TARGET_FID)]
    say("C21 rows outside WC by status:", rows_out.status.value_counts().to_dict())

    # ── C7 nearest-neighbour distances ───────────────────────────────────────────────────────────────────────────
    ok = gp[gp.point_status == "ok"].copy()
    ok = ok[ok.TARGET_FID.isin(fold.index)]
    fits = [("holdout", 0, [1, 2, 3, 4])] + [(f"cv{k}", k, [j for j in (1, 2, 3, 4) if j != k]) for k in (1, 2, 3, 4)]
    geod = Geod(ellps="WGS84")
    p = Proj("EPSG:32734")
    fac = p.get_factors(ok.lon.to_numpy(), ok.lat.to_numpy())
    k_scale = np.asarray(fac.meridional_scale)
    say(f"\nD2 scale factor of EPSG:32734 at the ok points: min {k_scale.min():.6f}, max {k_scale.max():.6f} "
        f"(distance error {100 * (k_scale.min() - 1):+.3f} % to {100 * (k_scale.max() - 1):+.3f} %); "
        f"lon range {ok.lon.min():.3f}..{ok.lon.max():.3f}")
    nn_rows, summ = [], []
    for name, f, trn in fits:
        ev = ok[ok.fold == f]
        tr_ = ok[ok.fold.isin(trn)]
        d, i = cKDTree(tr_[["x", "y"]].to_numpy()).query(ev[["x", "y"]].to_numpy(), k=1)
        nb = tr_.iloc[i]
        _, _, dg = geod.inv(ev.lon.to_numpy(), ev.lat.to_numpy(), nb.lon.to_numpy(), nb.lat.to_numpy())
        nn_rows.append(pd.DataFrame({"fit": name, "eval_fold": f, "TARGET_FID": ev.TARGET_FID.to_numpy(),
                                     "class": ev.cls.to_numpy(), "cluster": ev.cluster.to_numpy(),
                                     "nn_TARGET_FID": nb.TARGET_FID.to_numpy(), "nn_class": nb.cls.to_numpy(),
                                     "nn_dist_m_32734": d, "nn_dist_m_geodesic": dg}))
        q = np.percentile(d, [0, 5, 25, 50, 75, 95, 100])
        summ.append({"fit": name, "eval_fold": f, "train_folds": ",".join(map(str, trn)), "eval_points": len(ev),
                     "train_points": len(tr_), "min_m": q[0], "p5_m": q[1], "q1_m": q[2], "median_m": q[3],
                     "q3_m": q[4], "p95_m": q[5], "max_m": q[6], "pct_lt500": 100 * (d < 500).mean(),
                     "pct_lt100": 100 * (d < 100).mean(),
                     "max_rel_diff_vs_geodesic_pct": 100 * np.max(np.abs(d - dg) / dg)})
    nn = pd.concat(nn_rows, ignore_index=True)
    nn.to_csv(out / "c7_nn_points_v01.csv", index=False)
    summ = pd.DataFrame(summ)
    summ.to_csv(out / "c7_nn_summary_v01.csv", index=False)
    say("\nC7 NN distance evaluation point -> nearest training point of its fit (EPSG:32734, m):\n"
        + summ.round(1).to_string(index=False))
    cls_med = nn.groupby(["fit", "class"]).nn_dist_m_32734.median().unstack().round(0)
    cls_med.to_csv(out / "c7_nn_median_by_class_v01.csv")
    say("\nC7 median NN distance by fit x class (m):\n" + cls_med.to_string())
    ref = json.load(open(SPLIT))["nearest_neighbour_test_to_train"]
    say("\nsplit_metadata_v02 stored NN values (cross-check):")
    for k, v in ref.items():
        say(f"  {k}: {v}")

    # draft histogram (not a thesis figure; the thesis version is built in Phase6/figures)
    import matplotlib.pyplot as plt
    fs.apply_style()
    fig, axs = plt.subplots(1, 5, figsize=(fs.FULL, 4.2 * fs.CM), sharey=True)
    bins = np.logspace(1, np.log10(max(nn.nn_dist_m_32734.max(), 2e4)), 30)
    for ax, (name, *_r) in zip(axs, fits):
        v = nn.loc[nn.fit == name, "nn_dist_m_32734"]
        ax.hist(v, bins=bins, color=fs.INK, alpha=0.6)
        ax.axvline(v.median(), color="#D55E00", lw=1)
        ax.set_xscale("log")
        ax.set_title(f"{name} (n={len(v)})\nmedian {v.median():.0f} m", fontsize=7)
        ax.set_xlabel("NN distance (m)")
    axs[0].set_ylabel("points")
    fig.tight_layout()
    fig.savefig(out / "c7_nn_hist_draft_v01.png", dpi=200)
    (out / "qc_points_log_v01.txt").write_text("\n".join(log), encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1])
