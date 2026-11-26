"""Fig R4 (C7): nearest-neighbour distance from each evaluation point to the nearest training point of its fit
(split v02; holdout vs folds 1-4, each CV fold vs the other three), log-scaled histograms with medians marked.
Input: Phase 6 quick-check run (c7_nn_points_v01.csv; reproduces split_metadata_v02 values exactly).
"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fig6data_v01 as D  # noqa: E402
from common import figstyle_v01 as S  # noqa: E402

FIG_ID = "fig_R4_nn_distance_v01"
FITS = [("holdout", "Holdout (fold 0)\nvs folds 1–4"), ("cv1", "CV fold 1\nvs 2–4"), ("cv2", "CV fold 2\nvs 1, 3, 4"),
        ("cv3", "CV fold 3\nvs 1, 2, 4"), ("cv4", "CV fold 4\nvs 1–3")]


def main():
    S.apply_style()
    nn = D.read_csv(D.QUICK / "c7_nn_points_v01.csv")
    ref = json.loads(D.SPLIT.read_text())["nearest_neighbour_test_to_train"]
    ref_med = [v["median_m"] for v in ref.values()]
    meds = [round(nn[nn.fit == f].nn_dist_m_32734.median(), 1) for f, _ in FITS]
    assert meds == ref_med, (meds, ref_med)
    bins = np.logspace(1, np.log10(30000), 31)
    fig, axs = plt.subplots(1, 5, figsize=(S.FULL, 4.6 * S.CM), sharey=True)
    rows = []
    for ax, (f, lab) in zip(axs, FITS):
        v = nn.loc[nn.fit == f, "nn_dist_m_32734"]
        c = S.INK if f == "holdout" else S.INK_3
        h, _ = np.histogram(v, bins=bins)
        ax.hist(v, bins=bins, color=c, alpha=0.85, lw=0)
        med = v.median()
        ax.axvline(med, color=S.INK, lw=0.9, ls="--")
        ax.set_xscale("log")
        ax.set_xlim(10, 30000)
        ax.set_title(lab, fontsize=6.8)
        ax.text(0.03, 0.97, f"n = {len(v)}\nmedian {med:,.0f} m\n< 500 m: {100 * (v < 500).mean():.0f} %",
                transform=ax.transAxes, ha="left", va="top", fontsize=6,
                bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="none", alpha=0.9), zorder=5)
        ax.set_xticks([10, 100, 1000, 10000], ["10", "100", "1k", "10k"])
        ax.set_xlabel("Distance (m)")
        ax.grid(axis="y")
        ax.set_axisbelow(True)
        rows += [{"fit": f, "bin_lo_m": lo, "bin_hi_m": hi, "n_points": n} for lo, hi, n in zip(bins[:-1], bins[1:], h)]
        rows.append({"fit": f, "median_m": med, "n_points_total": len(v), "pct_lt500": 100 * (v < 500).mean()})
    axs[0].set_ylabel("Evaluation points")
    fig.tight_layout(w_pad=0.4)
    cap = (
        "Distance from each evaluation point to the nearest training point of the same fit (split v02: 2 km blocks, "
        "split random_state 71; unique points with status ok; training points = ok points of the training folds, "
        "points excluded in the VHR review are not training points). Holdout (black): fold 0 against folds 1–4 "
        "(the final models); grey: each CV fold against the other three. Logarithmic distance bins; dashed line = "
        f"median (holdout {meds[0]:,.0f} m; CV {min(meds[1:]):,.0f}–{max(meds[1:]):,.0f} m). The holdout lies "
        "closer to its training data than the CV folds do, partly because it is compared against four folds rather "
        "than three. Distances in EPSG:32734 (scale error −0.04 % to +0.19 % at the points; largest difference to "
        "the geodesic distance 0.2 %). Values reproduce the nearest-neighbour summary stored in "
        "split_metadata_v02.json. Source: Phase 6 quick checks phase6_quick_v01_20261122_151257.")
    p = S.save_fig(fig, D.FIG_ROOT / "ch3", FIG_ID, pd.DataFrame(rows), cap,
                   [D.QUICK / "c7_nn_points_v01.csv", D.SPLIT], __file__)
    print(p, meds)


if __name__ == "__main__":
    main()
