"""Fig A4 (RQ1, W9): class mean spectra ± SD (all 5,911 ok rows, all folds) with the top-5 25 nm groups of the
grouped permutation importance (fig A1c) hatched. (a) full range; (b) zoom 412-750 nm."""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figdata_v01 as D  # noqa: E402
from common import figstyle_v01 as S  # noqa: E402

FIG_ID = "fig_A4_class_spectra_v01"
N_TOP = 5


def draw(ax, cm, top, zoom):
    for r in top.itertuples():
        ax.axvspan(r.wl_start_nm - 2.5, r.wl_end_nm + 2.5, fill=False, hatch="////", ec="#BDBDBD", lw=0, zorder=0)
    for c in S.CLASS_IDS:
        g = cm[cm.class_id == c]
        if zoom:
            g = g[g.wavelength_nm <= 760]
        x, m, lo, hi = D.break_at_windows(g.wavelength_nm, g["mean"], g["mean"] - g["sd"], g["mean"] + g["sd"])
        ax.fill_between(x, lo, hi, color=S.CLASS_COLORS[c], alpha=0.10, lw=0, zorder=1)
        ax.plot(x, m, color=S.CLASS_COLORS[c], lw=1.1, zorder=3)
        every = 6 if zoom else 24
        ax.plot(x[::every], m[::every], S.CLASS_MARKERS[c], color=S.CLASS_COLORS[c], ms=3.2, mec="white",
                mew=0.4, zorder=4, ls="")
    ylim = ax.get_ylim()
    for r in top.itertuples():
        if not zoom and r.wl_end_nm <= 760:
            continue                                   # labelled in the zoom panel (b)
        ax.text((r.wl_start_nm + r.wl_end_nm) / 2, ylim[1] * 0.985, str(int(r.rank)), ha="center", va="top",
                fontsize=6.5, fontweight="bold", color=S.INK,
                bbox=dict(fc="white", ec="none", pad=0.4) if zoom else None)


def main():
    S.apply_style()
    cm = D.read_csv(D.IMP / "class_mean_spectra.csv")
    q = D.read_csv(D.IMP / "perm_group_summary.csv")
    top = q.sort_values("mean", ascending=False).head(N_TOP)
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(S.FULL, 7.2 * S.CM), gridspec_kw={"width_ratios": [2.1, 1],
                                                                                  "wspace": 0.22})
    ax.set_ylim(0, 0.45)
    draw(ax, cm, top[top.wl_start_nm > 0], zoom=False)
    S.wavelength_axis(ax)
    ax.set_ylabel("Surface reflectance")
    S.panel_label(ax, "a", x=-0.08, y=1.04)
    bx.set_ylim(0, 0.12)
    draw(bx, cm, top[top.wl_end_nm <= 760], zoom=True)
    bx.set_xlim(405, 760)
    bx.set_xticks([450, 550, 650, 750])
    bx.set_xlabel("Wavelength (nm)")
    bx.axvline(680, color=S.INK_3, lw=0.4, ls=":")
    bx.text(546, 1.01, "VIS", transform=bx.get_xaxis_transform(), ha="center", va="bottom", fontsize=6.5,
            color=S.INK_2)
    bx.text(715, 1.01, "RE", transform=bx.get_xaxis_transform(), ha="center", va="bottom", fontsize=6.5,
            color=S.INK_2)
    S.panel_label(bx, "b", x=-0.14, y=1.04)
    n = cm.groupby("class_id")[["n_rows", "n_points"]].first()
    hs = [Line2D([], [], color=S.CLASS_COLORS[c], marker=S.CLASS_MARKERS[c], mec="white", mew=0.4, ms=3.6, lw=1.1,
                 label=f"{S.CLASS_NAMES[c]} ({n.loc[c, 'n_rows']} / {n.loc[c, 'n_points']})") for c in S.CLASS_IDS]
    hs.append(plt.Rectangle((0, 0), 1, 1, fill=False, hatch="////", ec="#BDBDBD", lw=0,
                            label="top-5 importance groups (fig. A1c)"))
    fig.legend(handles=hs, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.2), fontsize=6.5,
               title="Class (rows / points)", title_fontsize=6.5, columnspacing=1.2, handlelength=2.0)

    out = cm.copy()
    out["class_name"] = out.class_id.map(S.CLASS_NAMES)
    topo = top.assign(kind="top5_group")[["kind", "rank", "group", "wl_start_nm", "wl_end_nm", "mean", "std"]]
    out = pd.concat([out.assign(kind="class_mean_sd"), topo.rename(columns={"mean": "perm_group_mean",
                                                                             "std": "perm_group_sd"})],
                    ignore_index=True)
    tops = "; ".join(f"{int(r.rank)}: {r.wl_start_nm:.0f}–{r.wl_end_nm:.0f} nm" for r in top.itertuples())
    cap = (f"Mean surface reflectance ± 1 SD of the six classes over all reference rows used in the models (status ok, "
           f"all folds; n = 5,911 rows / 3,068 points; per-class rows / points in the legend), after the canonical "
           f"pre-processing (369 bands, no clipping). Hatched: the five contiguous 25 nm groups with the largest "
           f"grouped permutation importance in the Raw model (fig. A1c; {tops}); ranks 4–5 are not consistent across "
           f"fits. Ranks 1–3 and 5 are labelled in (b). (b) Zoom on 412–750 nm, where four of the five groups lie; note the different y-scale. Grey "
           f"columns: removed water-absorption windows. Markers (every 24th band in a, every 6th in b) duplicate the "
           f"class colours for colour-vision-deficient readers. Row-level statistics: points observed by several "
           f"cubes contribute several rows. Source: importance_v01 run {D.IMP.name} (class_mean_spectra.csv, "
           f"perm_group_summary.csv).")
    p = S.save_fig(fig, D.FIG_ROOT / "ch3", FIG_ID, out, cap,
                   [D.IMP / "class_mean_spectra.csv", D.IMP / "perm_group_summary.csv"], __file__)
    print(p)


if __name__ == "__main__":
    main()
