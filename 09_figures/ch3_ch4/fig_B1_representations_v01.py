"""Fig B1 (F1): representations at native — point BA [95 % block-bootstrap CI] + letters; fold mean ± SD alongside."""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figdata_v01 as D  # noqa: E402
from common import figstyle_v01 as S  # noqa: E402

FIG_ID = "fig_B1_representations_v01"
MODELS = [("AB FE all", "FE all (44)"), ("LDA", "LDA (5)"), ("ICA", "ICA (30)"), (D.RAW, "Raw (369)"),
          ("MNF", "MNF (5)"), ("PCA", "PCA (4)")]


def letters_label(mc, bt):
    return mc if mc == bt else f"{mc} ({bt})"


def main():
    S.apply_style()
    t = D.table(D.STATS / "tables_ch3.md", "F1").set_index("Model")
    pw = D.pairwise("F1")
    L_mc = {m: t.loc[D.short(m), "Letters (McNemar)"] for m, _ in MODELS}
    L_bt = {m: t.loc[D.short(m), "Letters (boot BA)"] for m, _ in MODELS}
    ok1, n1 = D.check_letters(L_mc, pw, "sig_mcnemar")
    ok2, n2 = D.check_letters(L_bt, pw, "sig_boot")
    assert ok1 and ok2, "letters disagree with pairwise_F1.csv"

    rows = []
    for m, lab in MODELS:
        est, lo, hi = D.ci(m)
        fm, fsd = D.parse_mean_sd(t.loc[D.short(m), "CV BA mean ± SD (rows, cv1–4)"])
        assert abs(float(t.loc[D.short(m), "BA [95 % CI]"].split()[0]) - round(est, 3)) < 1e-9
        rows.append({"model": m, "label": lab, "point_BA": est, "ci_lo": lo, "ci_hi": hi,
                     "fold_mean_BA_rows": fm, "fold_sd_BA_rows": fsd,
                     "letters_mcnemar": L_mc[m], "letters_boot": L_bt[m]})
    df = pd.DataFrame(rows)

    fig, ax = plt.subplots(figsize=(S.SINGLE, 5.6 * S.CM))
    y = range(len(df))[::-1]
    for yi, r in zip(y, df.itertuples()):
        ax.plot([r.ci_lo, r.ci_hi], [yi + 0.12] * 2, color=S.INK, lw=1.2, solid_capstyle="round")
        ax.plot(r.point_BA, yi + 0.12, "o", color=S.INK, ms=4.5)
        ax.plot([r.fold_mean_BA_rows - r.fold_sd_BA_rows, r.fold_mean_BA_rows + r.fold_sd_BA_rows],
                [yi - 0.18] * 2, color=S.INK_3, lw=1.0)
        ax.plot(r.fold_mean_BA_rows, yi - 0.18, "D", mfc="white", mec=S.INK_3, ms=3.5, mew=0.9)
        ax.text(0.985, yi + 0.12, letters_label(r.letters_mcnemar, r.letters_boot), transform=ax.get_yaxis_transform(),
                ha="right", va="center", fontsize=7, color=S.INK)
    ax.text(0.985, len(df) - 0.45, "Letters", transform=ax.get_yaxis_transform(), ha="right", va="bottom",
            fontsize=6.5, color=S.INK_2)
    ax.set_yticks(list(y))
    ax.set_yticklabels(df.label)
    ax.set_ylim(-0.6, len(df) - 0.4)
    ax.set_xlim(0.45, 0.94)
    ax.set_xlabel("Balanced accuracy")
    ax.grid(axis="x")
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    h1 = ax.plot([], [], "o-", color=S.INK, ms=4, lw=1.2, label="Point BA, pooled OOF [95 % CI]")[0]
    h2 = ax.plot([], [], "D-", color=S.INK_3, mfc="white", ms=3.5, lw=1.0, label="Row BA, CV fold mean ± SD")[0]
    ax.legend(handles=[h1, h2], loc="upper center", bbox_to_anchor=(0.42, -0.2), ncol=1, handlelength=1.6)

    cap = (f"Balanced accuracy (BA) of the six representations at native resolution (RF Standard, control_16). "
           f"Black: point-level BA of the pooled out-of-fold (OOF) predictions (n = 3,068 points / 5,911 rows; each row "
           f"predicted by the model that did not train on it), with 95 % percentile CIs from a 2 km block bootstrap "
           f"(B = 10,000, fold-stratified). Grey: row-level BA, mean ± SD over the four spatial CV folds. Letters "
           f"(right): models sharing a letter are not significantly different (McNemar on point correctness, Cochran's "
           f"Q gate, Holm over 15 pairs); bootstrap-BA letters are given in brackets where they differ "
           f"(LDA vs ICA is significant by McNemar only). Numbers of model features in brackets after the name. "
           f"Source: Phase 4 stats run stats_v01_20261119_183806 (tables_ch3.md F1, ci_metrics.csv); letters "
           f"cross-checked against pairwise_F1.csv ({n1} pairs).")
    p = S.save_fig(fig, D.FIG_ROOT / "ch3", FIG_ID, df, cap,
                   [D.STATS / "tables_ch3.md", D.STATS / "ci_metrics.csv", D.STATS / "pairwise_F1.csv"], __file__)
    print(p)


if __name__ == "__main__":
    main()
