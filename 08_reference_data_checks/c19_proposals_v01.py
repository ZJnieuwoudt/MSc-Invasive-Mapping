"""Phase 6 C19 (v01): propose map-excerpt areas (selection aid + thumbnails; not thesis figures). Env: BioScape.

Usage: python c19_proposals_v01.py <out_dir>
Candidates: windows of WIN m x WIN m, centred on each holdout point, in ONE cube (D9), lying fully inside the 0.5 m RGB
aerial coverage, in clusters K02 / K10 / K15. Per window: holdout points of that cube (correct / wrong by AB FE all
and PCA at native, own fold = final model for holdout), all ok points of that cube, classes present, IAP classes
(P, E, A), share of the window with cube data (native AB FE all map != 255).
Greedy pick: score = n_holdout + 6 * n_IAP_classes_present + 3 * n_classes_present + 4 * (has a wrong holdout point)
with data share >= 0.6, no overlap with an earlier pick, at most MAX_PER_CLUSTER per cluster; then thumbnails.
"""
import sys
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from matplotlib.colors import ListedColormap
from rasterio.windows import from_bounds
from shapely.geometry import box

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "09_figures" / "reference_data"))
sys.path.insert(0, str(REPO))
import fig6data_v01 as D  # noqa: E402
from common import figstyle_v01 as S  # noqa: E402
from common.preprocessing import reproject_points  # noqa: E402

WIN = 1500.0
CLUSTERS = ("K02", "K10", "K15")
MAX_PER_CLUSTER = 3
N_PICK = 8
BEST = "AB FE all"


def cmap():
    cols = [S.CLASS_COLORS[k] for k in S.CLASS_IDS] + [S.UNCLASSIFIED_COLOR]
    return ListedColormap(cols)


def read_map(scid, rep, res, bounds):
    with rasterio.open(D.map_path(scid, rep, res)) as s:
        w = from_bounds(*bounds, transform=s.transform)
        a = s.read(1, window=w, boundless=True, fill_value=255)
        return a


def main(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    pts = D.points()
    p = D.read_csv(D.CH4 / "predictions_rows.csv", usecols=["row_id", "TARGET_FID", "scid", "fold", "resolution",
                                                             "representation", "true", "predicted", "status"])
    nat = p[(p.resolution == "native") & p.representation.isin([BEST, "PCA"])]
    piv = nat.pivot_table(index=["row_id", "TARGET_FID", "scid", "fold", "true"], columns="representation",
                          values="predicted", aggfunc="first").reset_index()
    piv = piv.merge(pts[["TARGET_FID", "x", "y", "cluster", "cls"]], on="TARGET_FID")
    piv = piv[piv.cluster.isin(CLUSTERS)]
    tiles = D.aerial_tiles()
    cov = tiles.geometry.union_all()
    cands = []
    for scid, d in piv.groupby("scid"):
        hold = d[d.fold == 0]
        if hold.empty:
            continue
        g, crs = D.check_grid(scid)
        xs, ys = reproject_points(d.x.values, d.y.values, "EPSG:32734", crs.to_wkt())
        d = d.assign(xc=xs, yc=ys)
        for _, c in d[d.fold == 0].iterrows():
            b = (c.xc - WIN / 2, c.yc - WIN / 2, c.xc + WIN / 2, c.yc + WIN / 2)
            win32734 = gpd.GeoSeries([box(*b)], crs=crs).to_crs(32734).iloc[0]
            if not win32734.within(cov):
                continue
            inn = d[(d.xc >= b[0]) & (d.xc < b[2]) & (d.yc >= b[1]) & (d.yc < b[3])]
            h = inn[inn.fold == 0]
            a = read_map(scid, BEST, "native", b)
            classes = sorted(set(inn.cls))
            iap = [k for k in ("P", "E", "A") if k in classes]
            wrong_best = int((h[BEST] != h["true"]).sum())
            wrong_pca = int((h["PCA"] != h["true"]).sum())
            cands.append({"scid": scid, "cluster": c.cluster, "centre_fid": c.TARGET_FID, "cx": c.xc, "cy": c.yc,
                          "crs": crs.to_string(), "native_px_m": round(g["dx"], 2), "n_holdout": len(h),
                          "n_ok_rows": len(inn), "classes": ",".join(classes), "iap": ",".join(iap),
                          "holdout_classes": ",".join(sorted(set(h.cls))), "wrong_ABFE": wrong_best,
                          "wrong_PCA": wrong_pca, "data_share": float((a != 255).mean()),
                          "w32734": win32734})
    cd = pd.DataFrame(cands)
    cd["score"] = (cd.n_holdout + 6 * cd.iap.str.len().clip(lower=0).where(cd.iap != "", 0).map(
        lambda v: 0) + 0)
    cd["n_iap"] = cd.iap.map(lambda s: len([k for k in s.split(",") if k]))
    cd["n_cls"] = cd.classes.map(lambda s: len([k for k in s.split(",") if k]))
    cd["score"] = cd.n_holdout + 6 * cd.n_iap + 3 * cd.n_cls + 4 * (cd.wrong_ABFE > 0)
    cd = cd[cd.data_share >= 0.6].sort_values("score", ascending=False)
    picks, used = [], []
    per = {k: 0 for k in CLUSTERS}
    # first pass guarantees each cluster, second fills by score
    for pass_ in (1, 2):
        for _, r in cd.iterrows():
            if len(picks) >= N_PICK:
                break
            if pass_ == 1 and per[r.cluster] >= 1:
                continue
            if per[r.cluster] >= MAX_PER_CLUSTER:
                continue
            if any(r.w32734.intersects(u) for u in used):
                continue
            picks.append(r)
            used.append(r.w32734)
            per[r.cluster] += 1
    if len(sys.argv) > 2:   # explicit list "scid:centre_fid,..." (proposal set after review of the greedy picks)
        want = [tuple(s.split(":")) for s in sys.argv[2].split(",")]
        picks = [cd[(cd.scid == s) & (cd.centre_fid == int(f))].iloc[0] for s, f in want]
    pk = pd.DataFrame(picks).reset_index(drop=True)
    pk.insert(0, "area", [f"X{i + 1}" for i in range(len(pk))])
    pk.drop(columns="w32734").to_csv(out / "c19_proposals_v01.csv", index=False)
    cd.drop(columns="w32734").to_csv(out / "c19_all_candidates_v01.csv", index=False)

    # thumbnails: aerial | AB FE all native | PCA native, holdout points correct (filled) / wrong (x)
    S.apply_style()
    n = len(pk)
    fig, axs = plt.subplots(n, 3, figsize=(S.FULL, 5.2 * S.CM * n))
    cm = cmap()
    for i, r in pk.iterrows():
        b = (r.cx - WIN / 2, r.cy - WIN / 2, r.cx + WIN / 2, r.cy + WIN / 2)
        crs = rasterio.crs.CRS.from_string(r.crs)
        rgb, ext, years, tiles_, covf, filled = D.aerial_rgb(b, crs, res=2.0)
        d = piv[piv.scid == r.scid]
        xs, ys = reproject_points(d.x.values, d.y.values, "EPSG:32734", crs.to_wkt())
        d = d.assign(xc=xs, yc=ys)
        d = d[(d.xc >= b[0]) & (d.xc < b[2]) & (d.yc >= b[1]) & (d.yc < b[3])]
        for j, rep in enumerate([None, BEST, "PCA"]):
            ax = axs[i, j]
            if rep is None:
                ax.imshow(D.stretch(rgb, filled), extent=ext)
                ax.set_title(f"{r.area} {r.cluster} · {r.scid} · photo {','.join(sorted(years))}", fontsize=6.5,
                             loc="left")
            else:
                a = read_map(r.scid, rep, "native", b).astype(float)
                m = np.ma.masked_where(a == 255, np.where(a == 6, 6, a))
                ax.imshow(m, cmap=cm, vmin=-0.5, vmax=6.5, extent=b and (b[0], b[2], b[1], b[3]),
                          interpolation="nearest")
                ax.set_title(f"{rep} native", fontsize=6.5, loc="left")
                for _, q in d[d.fold == 0].iterrows():
                    ok = q[rep] == q["true"]
                    ax.scatter(q.xc, q.yc, s=14 if ok else 18, marker=S.CLASS_MARKERS[int(q["true"])] if ok else "X",
                               facecolor=S.CLASS_COLORS[int(q["true"])] if ok else "white", edgecolor="black",
                               linewidth=0.5, zorder=5)
                for _, q in d[d.fold != 0].iterrows():
                    ax.scatter(q.xc, q.yc, s=3, color="black", zorder=4)
            ax.set_xlim(b[0], b[2])
            ax.set_ylim(b[1], b[3])
            ax.set_xticks([])
            ax.set_yticks([])
        axs[i, 2].text(1.02, 0.5, f"holdout {r.n_holdout}\nok rows {r.n_ok_rows}\nclasses {r.classes}\n"
                                  f"wrong AB/PCA {r.wrong_ABFE}/{r.wrong_PCA}\ndata {r.data_share:.0%}",
                       transform=axs[i, 2].transAxes, fontsize=6, va="center")
    fig.tight_layout()
    fig.savefig(out / "c19_thumbnails_v01.png", dpi=110)
    print(pk.drop(columns="w32734").to_string(index=False))
    print(f"candidates {len(cd)}; per cluster {cd.cluster.value_counts().to_dict()}")


if __name__ == "__main__":
    main(sys.argv[1])
