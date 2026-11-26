"""Fig R3 (C18): spectral heterogeneity of the evaluation pixels' neighbourhoods and cells. (a, b) share of
heterogeneous neighbourhoods / cells per class and scale for the two scores; (c, d) balanced accuracy of CV rows in
homogeneous vs heterogeneous cells (descriptive, no tests; * = a class with < 10 rows or missing in that bin).
Inputs: c18_analysis_v01_20261122_170809 (thresholds fixed before the join, c18_heterogeneity_v01_20261122_154946).
"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fig6data_v01 as D  # noqa: E402
from common import figstyle_v01 as S  # noqa: E402

FIG_ID = "fig_R3_heterogeneity_v01"
AN = D.OUT_ROOT / D.C.run("c18_analysis")
SCALES = ["native3x3", "10m", "20m", "30m", "60m"]
RESS = ["native", "10m", "20m", "30m", "60m"]
XL = ["native\n3×3", "10 m", "20 m", "30 m", "60 m"]
SC = {"sam_rad": "Spectral angle (mixed cover)", "bright_cv": "Brightness CV (shadow / gaps)"}
MODELS = [("AB FE all", S.INK, "o"), ("LDA", S.INK_2, "s"), ("Raw (~5.0nm)", S.INK_3, "^"), ("PCA", "#BDBDBD", "D")]


def main():
    S.apply_style()
    thr = json.loads((D.C18 / "c18_thresholds_v01.json").read_text())
    dist = D.read_csv(AN / "c18_distribution_v01.csv")
    ba = D.read_csv(AN / "c18_ba_by_bin_v01.csv")
    fig, axs = plt.subplots(2, 2, figsize=(S.FULL, 11.5 * S.CM))
    rows = []
    x = np.arange(len(SCALES))
    for j, (s, lab) in enumerate(SC.items()):
        ax = axs[0, j]
        for k in S.CLASS_IDS:
            d = dist[(dist.score == s) & (dist["class"] == S.CLASS_SHORT[k])].set_index("scale").loc[SCALES]
            ax.plot(x, d.pct_heterogeneous, color=S.CLASS_COLORS[k], marker=S.CLASS_MARKERS[k], ms=3.5, lw=1,
                    label=S.CLASS_NAMES[k])
            rows += [{"panel": f"share_{s}", "series": S.CLASS_NAMES[k], "scale": sc, "value": v, "n": n}
                     for sc, v, n in zip(SCALES, d.pct_heterogeneous, d.n)]
        d = dist[(dist.score == s) & (dist["class"] == "all")].set_index("scale").loc[SCALES]
        ax.plot(x, d.pct_heterogeneous, color=S.INK, lw=1.6, ls="--", label="all classes")
        rows += [{"panel": f"share_{s}", "series": "all", "scale": sc, "value": v, "n": n}
                 for sc, v, n in zip(SCALES, d.pct_heterogeneous, d.n)]
        ax.set_xticks(x, XL)
        ax.set_ylim(0, 80)
        ax.set_ylabel("Heterogeneous (%)")
        ax.set_title(f"{lab}\nthreshold {thr[s]['threshold']:.3f}"
                     + (" rad" if s == "sam_rad" else ""), fontsize=7.5, loc="left")
        ax.grid(axis="y")
        ax.set_axisbelow(True)
        S.panel_label(ax, "ab"[j], x=-0.1, y=1.1)
        ax = axs[1, j]
        for m, col, mk in MODELS:
            for b, ls, fill in (("homogeneous", "-", col), ("heterogeneous", "--", "white")):
                d = ba[(ba.score == s) & (ba.model == m) & (ba.eval_set == "CV") & (ba.bin == b)] \
                    .set_index("resolution").loc[RESS]
                ax.plot(x, d.BA, color=col, ls=ls, lw=1)
                ax.scatter(x, d.BA, marker=mk, s=12, facecolor=fill, edgecolor=col, lw=0.8, zorder=3)
                for xi, (v, f) in enumerate(zip(d.BA, d.flag_small)):
                    if f:
                        ax.text(xi + 0.08, v, "*", fontsize=8, color=col, va="center")
                rows += [{"panel": f"BA_{s}", "series": f"{m} | {b}", "scale": r, "value": v, "n": n,
                          "flag_small": f} for r, v, n, f in zip(RESS, d.BA, d.n_rows, d.flag_small)]
        ax.set_xticks(x, ["native", "10 m", "20 m", "30 m", "60 m"])
        ax.set_ylim(0.3, 0.95)
        ax.set_ylabel("Balanced accuracy (CV rows)")
        ax.grid(axis="y")
        ax.set_axisbelow(True)
        S.panel_label(ax, "cd"[j], x=-0.1, y=1.02)
    axs[0, 1].legend(loc="upper left", fontsize=6, ncol=2, handlelength=1.6)
    h = [Line2D([], [], color=c, marker=mk, ms=3.5, lw=1, label=m.replace(" (~5.0nm)", "")) for m, c, mk in MODELS]
    h += [Line2D([], [], color=S.INK, ls="-", lw=1, label="homogeneous"),
          Line2D([], [], color=S.INK, ls="--", lw=1, marker="o", mfc="white", ms=3.5, label="heterogeneous")]
    fig.tight_layout(h_pad=1.0, w_pad=1.5, rect=(0, 0.05, 1, 1))
    fig.legend(handles=h, loc="lower center", fontsize=6.3, ncol=6, handlelength=1.8, bbox_to_anchor=(0.5, 0.0))
    sm = dist[dist["class"] == "all"].set_index(["score", "scale"]).pct_heterogeneous
    cap = (
        "Spectral heterogeneity of the reference pixels' surroundings (C18; no reference polygons available). For "
        "each of the 5,911 evaluation rows, two scores were computed from the pre-processed native pixels with status "
        "ok (common/preprocessing.py) in its native 3×3 neighbourhood and in the 10 / 20 / 30 / 60 m cell that "
        "contains it (area-weighted, common/resample_v01.py cell geometry): the mean spectral angle of the pixels to "
        "the cell mean (mixed cover; panels a, c) and the coefficient of variation of the per-pixel mean reflectance "
        "(brightness: shadow and canopy gaps; panels b, d). A neighbourhood or cell is 'heterogeneous' when its score "
        "exceeds the 90th percentile of the native 3×3 scores (SAM "
        f"{thr['sam_rad']['threshold']:.4f} rad, brightness CV {thr['bright_cv']['threshold']:.4f}); thresholds were "
        "fixed and written before any comparison with predictions. (a, b) Share of heterogeneous neighbourhoods / "
        f"cells per class and scale (all classes at 60 m: SAM {sm[('sam_rad', '60m')]:.1f} %, brightness "
        f"{sm[('bright_cv', '60m')]:.1f} %). (c, d) Balanced accuracy (mean class recall) of the CV rows (folds 1–4, "
        "each scored by the fold model that did not see it) in homogeneous (solid) and heterogeneous (dashed, hollow "
        "markers) cells; descriptive, no tests; * = at least one class has fewer than 10 rows or is missing in that "
        "bin. Holdout values, the pooled values and per-class distributions are in the data file and in "
        "c18_analysis_v01_20261122_170809. At 10 m, the 532 rows of cubes with native pixel ≥ 10 m have no cell score "
        "(single pixel) and are left out; cells with valid area < 50 % are left out as in Chapter 4. The native 3×3 "
        "neighbourhood spans 5.4–35 m depending on the cube's pixel size; its score is not related to pixel size "
        "(Spearman ρ = 0.015).")
    p = S.save_fig(fig, D.FIG_ROOT / "ch3", FIG_ID, pd.DataFrame(rows), cap,
                   [AN / "c18_distribution_v01.csv", AN / "c18_ba_by_bin_v01.csv", D.C18 / "c18_thresholds_v01.json"],
                   __file__)
    print(p)


if __name__ == "__main__":
    main()
