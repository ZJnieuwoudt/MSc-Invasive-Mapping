"""Fig B5: row-normalised confusion matrices (pooled OOF, point level) for Raw, LDA and AB FE all at native."""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figdata_v01 as D  # noqa: E402
from common import figstyle_v01 as S  # noqa: E402

FIG_ID = "fig_B5_confusion_v01"
MODELS = [(D.RAW, "Raw (369 bands)"), ("LDA", "LDA (5)"), ("AB FE all", "FE all (44)")]
SHORTS = [S.CLASS_SHORT[c] for c in S.CLASS_IDS]
CMAP = LinearSegmentedColormap.from_list("ink", ["#FFFFFF", "#3A3A3A"])


def main():
    S.apply_style()
    cm = D.read_csv(D.STATS / "confusion_F1_F6.csv")
    cm = cm[(cm.family == "F1") & (cm.level == "point")]
    fig, axs = plt.subplots(1, 3, figsize=(S.FULL, 6.4 * S.CM), gridspec_kw={"wspace": 0.42})
    out = []
    for ax, (m, title) in zip(axs, MODELS):
        g = cm[cm.model == m]
        M = g.pivot(index="true", columns="pred", values="count").reindex(index=SHORTS, columns=SHORTS).fillna(0)
        n = M.sum(axis=1).values
        R = M.values / n[:, None]
        assert np.allclose(R, g.pivot(index="true", columns="pred", values="row_norm")
                           .reindex(index=SHORTS, columns=SHORTS).fillna(0).values)
        ax.imshow(R, cmap=CMAP, vmin=0, vmax=1)
        for i in range(6):
            for j in range(6):
                v = R[i, j] * 100
                ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=6.3,
                        color="white" if R[i, j] > 0.55 else (S.INK if v >= 0.5 else S.INK_3))
        ax.set_xticks(range(6))
        ax.set_yticks(range(6))
        ax.set_xticklabels(SHORTS)
        ax.set_yticklabels(SHORTS if ax is axs[0] else [""] * 6)
        ax.tick_params(length=0, pad=5)
        for sp in ax.spines.values():
            sp.set_visible(False)
        for k in range(6):          # class identity chips next to the labels (same palette as the maps)
            ax.add_patch(Rectangle((k - 0.35, 5.62), 0.7, 0.12, color=S.CLASS_COLORS[k], clip_on=False,
                                   transform=ax.transData))
            ax.add_patch(Rectangle((-0.74, k - 0.35), 0.12, 0.7, color=S.CLASS_COLORS[k], clip_on=False,
                                   transform=ax.transData))
        for i in range(6):
            ax.text(5.65, i, f"{int(n[i])}", ha="left", va="center", fontsize=6, color=S.INK_2)
        ax.text(5.65, -0.75, "n", ha="left", va="center", fontsize=6, color=S.INK_2)
        ax.set_xlabel("Predicted class")
        if ax is axs[0]:
            ax.set_ylabel("Reference class")
        ba = D.ci(m)[0]
        ax.set_title(f"{title}\npoint BA {ba:.3f}", fontsize=7.5, pad=10)
        for i, t in enumerate(SHORTS):
            for j, p in enumerate(SHORTS):
                out.append({"model": m, "true": t, "pred": p, "count": int(M.values[i, j]), "row_pct": R[i, j] * 100})
    import pandas as pd
    df = pd.DataFrame(out)
    cap = ("Row-normalised confusion matrices (% of the reference class) of the RF Standard models on raw bands, LDA "
           "and FE all at native resolution. Pooled out-of-fold predictions aggregated to points (a point's class "
           "probabilities are averaged over the image cubes that observed it; n = 3,068 points, per-class n at the "
           "right of each row). Diagonal = recall (producer's accuracy). Classes: P Pinus, E Eucalyptus, A Acacia, "
           "IF Indigenous Forest, FB Fynbos, RV Renosterveld (colour chips as in all figures and maps). Source: "
           "Phase 4 stats run stats_v01_20261119_183806 (confusion_F1_F6.csv, family F1, level point).")
    p = S.save_fig(fig, D.FIG_ROOT / "ch3", FIG_ID, df, cap, [D.STATS / "confusion_F1_F6.csv"], __file__)
    print(p)


if __name__ == "__main__":
    main()
