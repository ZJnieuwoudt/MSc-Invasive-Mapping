"""Fig C3: per-class recall vs pixel size for Raw and LDA (F5 all_valid, point level, 95 % block-bootstrap CIs).
One panel per class; Raw open grey, LDA filled black."""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figdata_v01 as D  # noqa: E402
from common import figstyle_v01 as S  # noqa: E402

FIG_ID = "fig_C3_class_recall_resolution_v01"
RES = ["native", "10m", "20m", "30m", "60m"]
RES_LBL = ["native", "10", "20", "30", "60"]
MODELS = [(D.RAW, "Raw", dict(mfc="white", mec=S.INK_2, color=S.INK_2, ls="--"), -0.09),
          ("LDA", "LDA", dict(mfc=S.INK, mec=S.INK, color=S.INK, ls="-"), 0.09)]


def main():
    S.apply_style()
    rows = []
    for m, lab, _, _ in MODELS:
        for c in S.CLASS_IDS:
            for res in RES:
                est, lo, hi = D.ci(f"{m} @ {res}", rowset="F5:all_valid", metric="recall", cls=S.CLASS_SHORT[c])
                rows.append({"model": m, "label": lab, "class": S.CLASS_SHORT[c], "class_name": S.CLASS_NAMES[c],
                             "resolution": res, "recall": est, "ci_lo": lo, "ci_hi": hi})
    df = pd.DataFrame(rows)
    fig, axs = plt.subplots(2, 3, figsize=(S.FULL, 10.5 * S.CM), sharex=True, sharey=True,
                            gridspec_kw={"hspace": 0.38, "wspace": 0.12})
    for ax, c in zip(axs.flat, S.CLASS_IDS):
        for m, lab, sty, off in MODELS:
            g = df[(df.model == m) & (df["class"] == S.CLASS_SHORT[c])].set_index("resolution").loc[RES]
            x = [i + off for i in range(len(RES))]
            ax.vlines(x, g.ci_lo, g.ci_hi, color=sty["color"], lw=0.9)
            ax.plot(x, g.recall, ls=sty["ls"], color=sty["color"], lw=0.9)
            ax.plot(x, g.recall, "o", mfc=sty["mfc"], mec=sty["mec"], ms=3.8, mew=0.9)
        d = {lab: (df[(df.model == m) & (df["class"] == S.CLASS_SHORT[c]) & (df.resolution == "60m")].recall.iloc[0] -
                   df[(df.model == m) & (df["class"] == S.CLASS_SHORT[c]) & (df.resolution == "native")].recall.iloc[0])
             for m, lab, _, _ in MODELS}
        ax.text(0.03, 0.04, f"native→60 m:  Raw {d['Raw']:+.2f},  LDA {d['LDA']:+.2f}", transform=ax.transAxes,
                fontsize=6, color=S.INK_2, ha="left", va="bottom")
        ax.add_patch(Rectangle((0, 1.035), 0.035, 0.07, transform=ax.transAxes, color=S.CLASS_COLORS[c],
                               clip_on=False))
        ax.set_title(S.CLASS_NAMES[c], loc="left", fontsize=7.5, pad=3, x=0.05)
        ax.set_xticks(range(len(RES)))
        ax.set_xticklabels(RES_LBL)
        ax.set_xlim(-0.5, 4.5)
        ax.set_ylim(0.0, 1.0)
        ax.grid(axis="y")
        ax.set_axisbelow(True)
    for ax in axs[:, 0]:
        ax.set_ylabel("Recall (point)")
    for ax in axs[-1, :]:
        ax.set_xlabel("Pixel size (m)")
    hs = [Line2D([], [], marker="o", mfc="white", mec=S.INK_2, color=S.INK_2, ls="--", label="Raw (369 bands)"),
          Line2D([], [], marker="o", mfc=S.INK, mec=S.INK, color=S.INK, ls="-", label="LDA (5)")]
    fig.legend(handles=hs, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.04))
    worst = df[df.resolution.isin(["native", "60m"])].pivot_table(index=["label", "class"], columns="resolution",
                                                                   values="recall")
    worst["d"] = worst["60m"] - worst["native"]
    w = {lab: worst.loc[lab].d.sort_values().index[:2].tolist() for lab in ["Raw", "LDA"]}
    cap = (f"Per-class recall (producer's accuracy) against pixel size for the RF models on raw bands (open "
           f"symbols, dashed) and on LDA (filled, solid), Chapter 4 variant all_valid (pooled out-of-fold "
           f"predictions aggregated to 3,066 points). Bars: 95 % 2 km block-bootstrap CIs (B = 10,000); the two "
           f"models are offset horizontally. Each panel gives the change in recall from native to 60 m. The largest "
           f"losses at 60 m are for {' and '.join(S.CLASS_NAMES[S.SHORT_TO_ID[k]] for k in w['Raw'])} with Raw and "
           f"{' and '.join(S.CLASS_NAMES[S.SHORT_TO_ID[k]] for k in w['LDA'])} with LDA (descriptive; per-class "
           f"recall was not tested between resolutions); Renosterveld recall instead rises (Raw "
           f"{worst.loc[('Raw', 'RV'), 'd']:+.2f}, LDA {worst.loc[('LDA', 'RV'), 'd']:+.2f}), i.e. coarse pixels are "
           f"assigned to Renosterveld more often, which a confusion matrix at 60 m would show. Eucalyptus CIs are wide because 61 % of its points lie in "
           f"two 2 km blocks. Source: Phase 4 stats run stats_v01_20261119_183806 (ci_metrics.csv, rowset "
           f"F5:all_valid, metric recall).")
    p = S.save_fig(fig, D.FIG_ROOT / "ch4", FIG_ID, df, cap, [D.STATS / "ci_metrics.csv"], __file__)
    print(p)
    print(worst.sort_values("d"))


if __name__ == "__main__":
    main()
