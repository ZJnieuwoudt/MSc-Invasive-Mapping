"""Fig R1 (C16): distribution of the reference points by class (ok vs excluded in the VHR review), AVIRIS-NG flight-line
footprints, Western Cape / Eastern Cape boundary, six regional insets (user-named groups of the 15 km single-linkage
clusters). Also writes the count tables tab_R1a/b/c (points and rows per class x area x fold, per class x acquisition
date, per class x cube). EPSG:32734 throughout.

v02 (2026-11-26, user request): drawing order IF, FB, RV first, then P, E, A on top (in every panel), smaller ok markers
with a thin white edge and alpha 0.85, so overlapping classes stay visible. Everything else as v01. The count tables
are computed (for the caption) but NOT rewritten: tab_R1*_v01 are unchanged and remain the table files.
"""
import json
import sys
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fig6data_v01 as D  # noqa: E402
from common import figstyle_v01 as S  # noqa: E402

FIG_ID = "fig_R1_sample_map_v02"
DRAW_ORDER = [3, 4, 5, 0, 1, 2]          # IF, FB, RV first; then P, E, A on top
WRITE_TABLES = False                      # v01 table files stay the reference; not overwritten
LAND = "#F2F2F2"
FOOT = "#9A9A9A"


def tables(pts):
    tab = D.read_csv(D.TABLE, usecols=["row_id", "TARGET_FID", "scid", "class_id", "status"])
    split = pd.DataFrame(json.loads(D.SPLIT.read_text())["rows"])[["row_id", "fold"]]
    ok = tab[tab.status == "ok"].merge(split, on="row_id")
    assert len(ok) == 5911 and ok.fold.notna().all()
    ok = ok.merge(pts[["TARGET_FID", "group", "cluster", "admin1"]], on="TARGET_FID")
    ok["cls"] = ok.class_id.map(S.CLASS_SHORT)
    ok["area"] = ok.group.map(lambda g: f"{g} {D.GROUPS[g][0]}")
    ok["date"] = pd.to_datetime(ok.scid.str[3:11], format="%Y%m%d").dt.strftime("%Y-%m-%d")
    order = ["P", "E", "A", "IF", "FB", "RV"]
    a = ok.groupby(["area", "fold", "cls"]).agg(points=("TARGET_FID", "nunique"), rows=("row_id", "size")) \
        .unstack("cls").fillna(0).astype(int)
    a = a.reindex(columns=pd.MultiIndex.from_product([["points", "rows"], order]), fill_value=0)
    a[("points", "total")] = a["points"].sum(1)
    a[("rows", "total")] = a["rows"].sum(1)
    b = ok.groupby(["date", "cls"]).agg(points=("TARGET_FID", "nunique"), rows=("row_id", "size")).unstack("cls") \
        .fillna(0).astype(int).reindex(columns=pd.MultiIndex.from_product([["points", "rows"], order]), fill_value=0)
    b[("cubes", "n")] = ok.groupby("date").scid.nunique()
    c = ok.groupby(["scid", "cls"]).size().unstack(fill_value=0).reindex(columns=order, fill_value=0)
    c["date"] = pd.to_datetime(c.index.str[3:11], format="%Y%m%d").strftime("%Y-%m-%d")
    if not WRITE_TABLES:
        return ok
    out = D.FIG_ROOT / "ch3"
    a.to_csv(out / "tab_R1a_points_rows_class_area_fold_v01.csv")
    b.to_csv(out / "tab_R1b_points_rows_class_date_v01.csv")
    c.to_csv(out / "tab_R1c_rows_class_cube_v01.csv")

    def md(df):
        df = df.copy()
        df.columns = [" ".join(map(str, c)).strip() if isinstance(c, tuple) else str(c) for c in df.columns]
        df = df.reset_index()
        h = "| " + " | ".join(map(str, df.columns)) + " |\n|" + "---|" * len(df.columns) + "\n"
        return h + "\n".join("| " + " | ".join(map(str, r)) + " |" for r in df.itertuples(index=False))
    pa = ok.groupby(["area", "cls"]).TARGET_FID.nunique().unstack(fill_value=0).reindex(columns=order, fill_value=0)
    pa["total"] = pa.sum(1)
    txt = ("# Tables R1 (C16): reference points and rows (status ok; 5,911 rows, "
           f"{ok.TARGET_FID.nunique():,} points)\n\nArea = user-named group of 15 km single-linkage clusters. "
           "Fold 0 = holdout, 1–4 = CV (split v02, 2 km blocks). Points = unique TARGET_FID; rows = point × image cube.\n\n"
           "## R1a-summary: points per area × class\n\n" + md(pa) +
           "\n\n## R1a: points and rows per area × fold × class\n\n" + md(a) +
           "\n\n## R1b: points and rows per acquisition date × class (date of the image cube)\n\n" + md(b) +
           "\n\nR1c (rows per cube × class, " + f"{len(c)} cubes): tab_R1c_rows_class_cube_v01.csv\n")
    (out / "tab_R1_tables_v01.md").write_text(txt, encoding="utf-8")
    return ok


def draw_points(ax, pts, s_ok, s_ex):
    for k, cls in enumerate(DRAW_ORDER):
        d = pts[(pts.cls == S.CLASS_SHORT[cls]) & (pts.point_status == "ok")]
        ax.scatter(d.x, d.y, s=s_ok, marker=S.CLASS_MARKERS[cls], facecolor=S.CLASS_COLORS[cls], edgecolor="white",
                   linewidth=0.2, alpha=0.85, zorder=6 + 0.1 * k)
    for cls in S.CLASS_IDS:
        d = pts[(pts.cls == S.CLASS_SHORT[cls]) & (pts.point_status == "excluded_sample")]
        ax.scatter(d.x, d.y, s=s_ex, marker=S.CLASS_MARKERS[cls], facecolor="white", edgecolor=S.INK,
                   linewidth=0.5, zorder=7.5)


def main():
    S.apply_style()
    pts = D.points()
    ok_rows = tables(pts)
    show = pts[pts.point_status.isin(["ok", "excluded_sample"])].copy()
    hidden = pts[~pts.point_status.isin(["ok", "excluded_sample"])]
    adm = gpd.read_file(D.ADMIN / "zaf_admin1.shp").to_crs(32734)
    ql = gpd.read_file(D.QL / "quicklooks_merged.shp").to_crs(32734)
    ql["geometry"] = ql.geometry.simplify(30)

    W, H = S.FULL, 16.8 * S.CM
    fig = plt.figure(figsize=(W, H))
    gs = fig.add_gridspec(3, 1, height_ratios=[0.62, 1, 0.62], hspace=0.13,
                          left=0.01, right=0.99, top=0.99, bottom=0.08)
    ax = fig.add_subplot(gs[0, 0])
    row1 = gs[1, 0].subgridspec(1, 3, wspace=0.06)
    row2 = gs[2, 0].subgridspec(1, 3, wspace=0.06, width_ratios=[0.62, 0.62, 2.3])
    inset_axes = [fig.add_subplot(row1[0, i]) for i in range(3)] + [fig.add_subplot(row2[0, i]) for i in range(3)]

    def fitted(a, d, pad=2500):
        pos = a.get_position()
        r = (pos.height * H) / (pos.width * W)
        cx, cy = (d.x.min() + d.x.max()) / 2, (d.y.min() + d.y.max()) / 2
        hw = max((d.x.max() - d.x.min()) / 2 + pad, ((d.y.max() - d.y.min()) / 2 + pad) / r)
        return cx - hw, cx + hw, cy - hw * r, cy + hw * r

    lims = {g: fitted(inset_axes[k], show[show.cluster.isin(ks)]) for k, (g, (_, ks)) in enumerate(D.GROUPS.items())}
    pos = ax.get_position()
    r0 = (pos.height * H) / (pos.width * W)
    x0 = min(min(v[0] for v in lims.values()), show.x.min()) - 8000
    x1 = max(max(v[1] for v in lims.values()), show.x.max()) + 8000
    yc = (min(v[2] for v in lims.values()) + max(v[3] for v in lims.values())) / 2
    yh = max((max(v[3] for v in lims.values()) - min(v[2] for v in lims.values())) / 2 + 8000, (x1 - x0) * r0 / 2)
    x_c, x_h = (x0 + x1) / 2, yh / r0
    x0, x1, y0, y1 = x_c - x_h, x_c + x_h, yc - yh, yc + yh
    adm.plot(ax=ax, color=LAND, edgecolor="none", zorder=1)
    adm.boundary.plot(ax=ax, color=S.INK_2, lw=0.6, zorder=2)
    ql.boundary.plot(ax=ax, color=FOOT, lw=0.2, alpha=0.6, zorder=3)
    draw_points(ax, show, 1.4, 2.5)
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_aspect("equal")
    ax.set_facecolor("white")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(True)
        s.set_color(S.INK_3)
        s.set_linewidth(0.5)
    for name, (lx, ly, ha) in {"Western Cape": (0.45, 0.93, "center"), "Eastern Cape": (0.985, 0.97, "right")}.items():
        ax.text(lx, ly, name, transform=ax.transAxes, fontsize=6.5, color=S.INK_2, ha=ha, va="top",
                style="italic", bbox=dict(fc=LAND, ec="none", pad=0.5), zorder=10)
    D.scale_bar(ax, 50000, loc=(0.03, 0.08), color=S.INK, halo="white", fs=6)
    D.north_arrow(ax, loc=(0.975, 0.55), size=0.25, color=S.INK, halo="white")
    ax.text(0.99, 0.03, "EPSG:32734 (WGS 84 / UTM 34S)", transform=ax.transAxes, fontsize=5.5, color=S.INK_2,
            ha="right", va="bottom")
    data = []
    for k, (g, (gname, ks)) in enumerate(D.GROUPS.items()):
        d = show[show.cluster.isin(ks)]
        lx0, lx1, ly0, ly1 = lims[g]
        ax.add_patch(Rectangle((lx0, ly0), lx1 - lx0, ly1 - ly0, fill=False, ec=S.INK, lw=0.6, zorder=8))
        ax.text(lx0, ly1 + 1500, str(g), fontsize=6.5, fontweight="bold", ha="left", va="bottom", zorder=9)
        a = inset_axes[k]
        adm.plot(ax=a, color=LAND, edgecolor="none", zorder=1)
        adm.boundary.plot(ax=a, color=S.INK_2, lw=0.7, zorder=2)
        ql.boundary.plot(ax=a, color=FOOT, lw=0.25, alpha=0.6, zorder=3)
        draw_points(a, show, 4.2, 8)
        a.set_xlim(lx0, lx1)
        a.set_ylim(ly0, ly1)
        a.set_aspect("equal")
        a.set_xticks([])
        a.set_yticks([])
        for s in a.spines.values():
            s.set_visible(True)
            s.set_color(S.INK_3)
            s.set_linewidth(0.5)
        n_ok = int((d.point_status == "ok").sum())
        n_ex = int((d.point_status == "excluded_sample").sum())
        a.set_title(f"{g}  {gname}", fontsize=7, loc="left", pad=2)
        a.text(0.98, 0.02, f"{n_ok} ok" + (f" + {n_ex} excl." if n_ex else ""), transform=a.transAxes, fontsize=6,
               ha="right", va="bottom", color=S.INK, bbox=dict(fc="white", ec="none", alpha=0.8, pad=0.8), zorder=10)
        span = lx1 - lx0
        bar = [1000, 2000, 5000, 10000, 20000, 50000]
        bar = max(b for b in bar if b <= span / 3.5)
        D.scale_bar(a, bar, loc=(0.05, 0.05), color=S.INK, halo="white", fs=5.5)
        for _, r in d.iterrows():
            data.append({"TARGET_FID": r.TARGET_FID, "class": r.cls, "point_status": r.point_status, "x": r.x,
                         "y": r.y, "cluster": r.cluster, "group": g, "group_name": gname, "province": r.admin1})
    h = [Line2D([], [], ls="", marker=S.CLASS_MARKERS[c], ms=4.5, mfc=S.CLASS_COLORS[c], mec="white", mew=0.3,
                label=S.CLASS_NAMES[c]) for c in S.CLASS_IDS]
    h += [Line2D([], [], ls="", marker="o", ms=4.5, mfc="white", mec=S.INK, mew=0.6,
                 label="excluded in VHR review (hollow, class marker)"),
          Line2D([], [], color=FOOT, lw=0.8, label="AVIRIS-NG flight-line footprints"),
          Line2D([], [], color=S.INK_2, lw=0.8, label="province boundary")]
    fig.legend(handles=h, loc="lower center", ncol=5, fontsize=6.3, bbox_to_anchor=(0.5, 0.0), handletextpad=0.3,
               columnspacing=1.0)
    ec = show[show.admin1 == "Eastern Cape"]
    n_ec_ok = int((ec.point_status == "ok").sum())
    n_ec_ex = int((ec.point_status == "excluded_sample").sum())
    ec_rows = int(ok_rows[ok_rows.admin1 == "Eastern Cape"].shape[0])
    n_ok = int((show.point_status == "ok").sum())
    n_ex = int((show.point_status == "excluded_sample").sum())
    cap = (f"Reference points by class: {n_ok:,} points with at least one usable AVIRIS-NG pixel (status ok; "
           f"{len(ok_rows):,} point × image-cube rows) as filled markers, and {n_ex} points excluded in the VHR review "
           f"as hollow markers (class marker shape). Grey outlines: footprints of the {len(ql)} AVIRIS-NG flight lines "
           f"(BioSCape {D.FLIGHT_YEAR}; quicklooks_merged.shp; overlaps visible). Top: whole study area with the six "
           f"inset areas (1–6); dark lines: province boundaries (zaf_admin1). {len(ec)} of the plotted points lie in the "
           f"Eastern Cape ({n_ec_ok} ok, {ec_rows} rows; {n_ec_ex} excluded), east of the Western Cape boundary in "
           f"inset 6 (Kou-Kamma, Kouga and Nelson Mandela Bay municipalities). Not plotted: {len(hidden)} points without a "
           f"usable cube row ({int((hidden.point_status == 'no_cube').sum())} outside every flight line, "
           f"{int(hidden.point_status.str.startswith('other').sum())} with only void pixels). Insets are the "
           f"user-named groups of 15 km single-linkage clusters of the points; counts per class, area, fold and date "
           f"in Tables R1a–c (tab_R1*_v01). Drawing order: Indigenous Forest, Fynbos and Renosterveld first, then Pinus, Eucalyptus and Acacia on top (semi-transparent markers), so that overlapping classes stay visible. CRS EPSG:32734 (WGS 84 / UTM 34S) for all panels; scale bars per panel, north up.")
    p = S.save_fig(fig, D.FIG_ROOT / "ch3", FIG_ID, pd.DataFrame(data), cap,
                   [D.QUICK / "points_v01.csv", D.QUICK / "clusters_v01.csv", D.TABLE, D.SPLIT,
                    D.ADMIN / "zaf_admin1.shp", D.QL / "quicklooks_merged.shp"], __file__)
    print(p, len(show), len(ec), n_ec_ok)


if __name__ == "__main__":
    main()
