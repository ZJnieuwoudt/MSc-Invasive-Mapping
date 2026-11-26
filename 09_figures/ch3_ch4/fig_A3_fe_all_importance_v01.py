"""Fig A3 (RQ1): importance of the 44 AB FE all features, grouped by source (PCA / LDA / ICA / MNF).
(a) Gini, final fit; (b) single-feature permutation, final fit on the holdout (mean ± SD over 10 permutations);
(c) Gini summed per source and (d) block permutation of all features of a source — both mean ± SD over the 5 fits
(identity-free, so comparable across fits). Per-feature values are final-fit only because ICA components are not
identifiable across fits (importance_v01 ica_matching.csv)."""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figdata_v01 as D  # noqa: E402
from common import figstyle_v01 as S  # noqa: E402

FIG_ID = "fig_A3_fe_all_importance_v01"
SOURCES = ["LDA", "MNF", "PCA", "ICA"]
SRC_SHADE = {"LDA": S.INK, "MNF": "#5E5E5E", "PCA": "#8F8F8F", "ICA": "#B8B8B8"}


def main():
    S.apply_style()
    gi = D.read_csv(D.IMP / "fe_gini_per_fit.csv")
    pi = D.read_csv(D.IMP / "fe_perm_per_repeat.csv")
    src_pi = D.read_csv(D.IMP / "fe_source_per_repeat.csv")
    gi["source"] = gi.feature.str.split("_").str[0]
    fin = gi[gi.fit == "final"].set_index("feature")
    pf = pi[pi.fit == "final"].groupby("feature").ba_drop.agg(["mean", "std"])
    order = []
    for s in SOURCES:
        f = fin[fin.source == s]
        if s == "ICA":
            order += list(f.sort_values("gini", ascending=False).index)
        else:
            order += sorted(f.index, key=lambda n: int(n.split("_")[1]))
    per = pd.DataFrame({"feature": order, "source": [o.split("_")[0] for o in order],
                        "gini_final": fin.loc[order, "gini"].values,
                        "perm_final_mean": pf.loc[order, "mean"].values, "perm_final_sd": pf.loc[order, "std"].values})
    gsum = gi.groupby(["fit", "source"]).gini.sum().groupby("source").agg(["mean", "std"]).reindex(SOURCES)
    psrc = src_pi.groupby(["fit", "source"]).ba_drop.mean().groupby("source").agg(["mean", "std"]).reindex(SOURCES)

    fig = plt.figure(figsize=(S.FULL, 15.5 * S.CM))
    gs = fig.add_gridspec(2, 3, width_ratios=[1, 1, 1.05], height_ratios=[1, 1], wspace=0.18, hspace=0.45)
    ax_a = fig.add_subplot(gs[:, 0])
    ax_b = fig.add_subplot(gs[:, 1], sharey=ax_a)
    ax_c = fig.add_subplot(gs[0, 2])
    ax_d = fig.add_subplot(gs[1, 2])
    ypos, y, prev = [], 0.0, None
    for s in per.source:
        if prev is not None and s != prev:
            y += 0.8
        ypos.append(y)
        y += 1
        prev = s
    ypos = -np.array(ypos)
    cols = [SRC_SHADE[s] for s in per.source]
    ax_a.barh(ypos, per.gini_final, height=0.75, color=cols, lw=0)
    ax_b.barh(ypos, per.perm_final_mean, height=0.75, color=cols, lw=0)
    ax_b.errorbar(per.perm_final_mean, ypos, xerr=per.perm_final_sd, fmt="none", ecolor=S.INK_2, elinewidth=0.6)
    ax_b.axvline(0, color=S.INK_2, lw=0.6)
    ax_a.set_yticks(ypos)
    ax_a.set_yticklabels([f.replace("_", " ") for f in per.feature], fontsize=5.8)
    ax_a.tick_params(axis="y", length=0)
    plt.setp(ax_b.get_yticklabels(), visible=False)
    ax_b.tick_params(axis="y", length=0)
    ax_a.set_ylim(ypos.min() - 0.8, 0.8)
    ax_a.set_xlabel("Gini importance (final fit)")
    ax_b.set_xlabel("ΔBA, feature permuted\n(final fit, holdout; mean ± SD)")
    for a in (ax_a, ax_b):
        a.grid(axis="x")
        a.set_axisbelow(True)
    S.panel_label(ax_a, "a", x=-0.25, y=1.0)
    S.panel_label(ax_b, "b", x=-0.03, y=1.0)
    # source brackets on (a)
    for s in SOURCES:
        yy = ypos[per.source.values == s]
        ax_a.annotate("", xy=(-0.33, yy.max() + 0.4), xytext=(-0.33, yy.min() - 0.4), xycoords=("axes fraction", "data"),
                      arrowprops=dict(arrowstyle="-", color=S.INK_2, lw=0.8), annotation_clip=False)
        ax_a.text(-0.37, yy.mean(), s, transform=ax_a.get_yaxis_transform(), rotation=90, ha="center", va="center",
                  fontsize=7, color=S.INK)

    for ax, d, xl, lab in [(ax_c, gsum, "Gini importance,\nsummed per source", "c"),
                           (ax_d, psrc, "ΔBA, all features of the\nsource permuted together", "d")]:
        yy = -np.arange(len(SOURCES))
        ax.barh(yy, d["mean"], height=0.6, color=[SRC_SHADE[s] for s in SOURCES], lw=0)
        ax.errorbar(d["mean"], yy, xerr=d["std"], fmt="none", ecolor=S.INK, elinewidth=0.8)
        ax.set_yticks(yy)
        ax.set_yticklabels([f"{s} ({int((per.source == s).sum())})" for s in SOURCES])
        ax.tick_params(axis="y", length=0)
        ax.set_xlabel(xl)
        ax.set_xlim(0, None)
        ax.grid(axis="x")
        ax.set_axisbelow(True)
        for yi, (m, sd) in zip(yy, d[["mean", "std"]].values):
            ax.text(m + sd + ax.get_xlim()[1] * 0.02, yi, f"{m:.3f}", va="center", fontsize=6.3, color=S.INK)
        ax.set_xlim(0, (d["mean"] + d["std"]).max() * 1.3)
        ax.set_title("mean ± SD, 5 fits", fontsize=6.8, loc="left", color=S.INK_2, pad=3)
        S.panel_label(ax, lab, x=-0.3, y=1.0)

    out = pd.concat([per.assign(panel="a/b"),
                     gsum.reset_index().rename(columns={"mean": "gini_sum_mean", "std": "gini_sum_sd"}).assign(panel="c"),
                     psrc.reset_index().rename(columns={"mean": "perm_block_mean", "std": "perm_block_sd"})
                     .assign(panel="d")], ignore_index=True)
    lda_share = gsum.loc["LDA", "mean"]
    cap = (f"Importance of the 44 features of the FE all model (RF Standard on PCA 1–4, LDA 1–5, ICA 1–30 and "
           f"MNF 1–5, all fitted on the 369 canonical bands), grouped by source. (a) Gini importance of each feature in "
           f"the final fit. (b) Permutation importance of each feature in the final fit: drop in row-level balanced "
           f"accuracy (BA) on the holdout (1,274 rows), mean ± SD over 10 permutations. ICA features are sorted by "
           f"final-fit Gini. (c) Gini importance summed per source and (d) the BA drop when all features of one "
           f"source are permuted together, on each fit's own out-of-fold rows; both are mean ± SD over the five fits "
           f"(CV folds 1–4 and final), which is possible because these totals do not depend on component identity. "
           f"Per-feature values are shown for the final fit only, because ICA components are not identifiable across "
           f"fits: ICA components do not match across fits (Hungarian matching on component scores, median |r| 0.79, "
           f"minimum 0.14). LDA carries {lda_share:.0%} of the summed "
           f"Gini importance, and permuting the five LDA features lowers BA by {psrc.loc['LDA', 'mean']:.3f}, against "
           f"≤ {psrc.drop('LDA')['mean'].max():.3f} for any other source. Source: importance_v01 run {D.IMP.name}.")
    p = S.save_fig(fig, D.FIG_ROOT / "ch3", FIG_ID, out, cap,
                   [D.IMP / "fe_gini_per_fit.csv", D.IMP / "fe_perm_per_repeat.csv", D.IMP / "fe_source_per_repeat.csv"],
                   __file__)
    print(p)


if __name__ == "__main__":
    main()
