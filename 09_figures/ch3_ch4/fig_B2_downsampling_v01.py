"""Fig B2 (F2, F2b): BA vs nominal band width. (a) Raw bands, DS×2…×32; (b) PCA / LDA / ICA / MNF fitted on DS×2/4/8.
Significance vs each model's own no-downsampling baseline (* both tests; (*) McNemar only; ns)."""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figdata_v01 as D  # noqa: E402
from common import figstyle_v01 as S  # noqa: E402

FIG_ID = "fig_B2_downsampling_v01"
WIDTH = {1: 5.0, 2: 10.0, 4: 20.0, 8: 40.1, 16: 80.1, 32: 160.3}
REP_STYLE = {"LDA": (S.INK, "o", "-"), "ICA": ("#4D4D4D", "s", "--"), "MNF": ("#808080", "^", "-."),
             "PCA": ("#A6A6A6", "D", ":")}


def ds_label(n, base=None):
    w = {2: "10.0", 4: "20.0", 8: "40.1", 16: "80.1", 32: "160.3"}[n]
    core = f"DS×{n} (~{w}nm)"
    if n >= 16:
        return f"SIM {core}" if base is None else f"SIM {base}+{core}"
    return core if base is None else f"{base}+{core}"


def mark(pw, a, b):
    r = pw[(pw.model_A == a) & (pw.model_B == b)]
    assert len(r) == 1, (a, b)
    return D.sig_mark(r.iloc[0])


SYM = {"both": "*", "mcnemar": "(*)", "ns": "ns", "boot": "*ᴮ"}


def main():
    S.apply_style()
    rows = []
    pw2 = D.pairwise("F2")
    t2 = D.table(D.STATS / "tables_ch3.md", "F2 — Spectral").set_index("Model")
    est, lo, hi = D.ci(D.RAW)
    rows.append({"panel": "a", "base": "Raw", "model": D.RAW, "n_combine": 1, "width_nm": 5.0, "BA": est, "lo": lo,
                 "hi": hi, "sig_vs_base": ""})
    for n in [2, 4, 8, 16, 32]:
        m = ds_label(n)
        est, lo, hi = D.ci(m)
        s = mark(pw2, D.RAW, m)
        tr = t2.loc[D.short(m)]
        assert (s == "both") == (tr["McNemar"] == "✱" and tr["boot"] == "✱") or s == "mcnemar"
        rows.append({"panel": "a", "base": "Raw", "model": m, "n_combine": n, "width_nm": WIDTH[n], "BA": est,
                     "lo": lo, "hi": hi, "sig_vs_base": s})
    pw2b = D.pairwise("F2b")
    for base in ["LDA", "ICA", "MNF", "PCA"]:
        est, lo, hi = D.ci(base)
        rows.append({"panel": "b", "base": base, "model": base, "n_combine": 1, "width_nm": 5.0, "BA": est, "lo": lo,
                     "hi": hi, "sig_vs_base": ""})
        for n in [2, 4, 8]:
            m = ds_label(n, base)
            est, lo, hi = D.ci(m)
            rows.append({"panel": "b", "base": base, "model": m, "n_combine": n, "width_nm": WIDTH[n], "BA": est,
                         "lo": lo, "hi": hi, "sig_vs_base": mark(pw2b, base, m)})
    df = pd.DataFrame(rows)

    fig = plt.figure(figsize=(S.FULL, 8.0 * S.CM))
    gs = fig.add_gridspec(2, 3, width_ratios=[1.35, 1, 1], wspace=0.32, hspace=0.55)
    ax_a = fig.add_subplot(gs[:, 0])
    axes = {"Raw": ax_a, "PCA": fig.add_subplot(gs[0, 1]), "LDA": fig.add_subplot(gs[0, 2]),
            "ICA": fig.add_subplot(gs[1, 1]), "MNF": fig.add_subplot(gs[1, 2])}
    SPAN = 0.20                                   # identical y-span in every (b) panel: slopes comparable
    for b, ax in axes.items():
        g = df[df.base == b].sort_values("width_nm")
        x = g.width_nm.values
        ax.plot(x, g.BA, "-", color=S.INK, lw=1.0, zorder=2)
        ax.vlines(x, g.lo, g.hi, color=S.INK, lw=1.0, zorder=2)
        ax.plot(x, g.BA, "o", color=S.INK, ms=3.8, mec="white", mew=0.5, zorder=3)
        for xi, r in zip(x, g.itertuples()):
            if r.sig_vs_base:
                ax.text(xi, r.hi + 0.005, SYM[r.sig_vs_base], ha="center", va="bottom", fontsize=6.5,
                        color=S.INK if r.sig_vs_base != "ns" else S.INK_3)
        ax.set_xscale("log", base=2)
        ax.minorticks_off()
        ax.grid(axis="y")
        ax.set_axisbelow(True)
        if b == "Raw":
            ax.set_xticks(list(WIDTH.values()))
            ax.set_xticklabels(["5", "10", "20", "40", "80", "160"])
            ax.set_xlim(4.2, 200)
            ax.set_ylim(0.55, 0.85)
            ax.set_ylabel("Balanced accuracy (point, pooled OOF)")
            ax.set_xlabel("Nominal band width (nm)")
            ax.set_title("Raw bands averaged (DS×N)", loc="left", fontsize=7.5, color=S.INK, pad=10)
            S.panel_label(ax, "a", x=-0.18, y=1.02)
        else:
            ax.set_xticks([5.0, 10.0, 20.0, 40.1])
            ax.set_xticklabels(["5", "10", "20", "40"])
            ax.set_xlim(4.0, 52)
            mid = (g.lo.min() + g.hi.max()) / 2
            ax.set_ylim(round(mid - SPAN / 2, 2), round(mid - SPAN / 2, 2) + SPAN)
            ax.yaxis.set_major_locator(plt.MultipleLocator(0.05))
            ax.yaxis.set_major_formatter(plt.FormatStrFormatter("%.2f"))
            ax.set_title(f"{b} on DS×N", loc="left", fontsize=7.5, color=S.INK, pad=8)
            if b in ("ICA", "MNF"):
                ax.set_xlabel("Nominal band width (nm)")
    S.panel_label(axes["PCA"], "b", x=-0.22, y=1.04)

    cap = ("Effect of spectral downsampling on balanced accuracy (BA). (a) RF on raw bands averaged over N adjacent "
           "bands (DS×N; N = 2…32, nominal width ~5 nm × N); DS×16 and DS×32 are the simulation rows of control_16. "
           "(b) PCA, LDA, ICA and MNF fitted on DS×2/4/8 bands; transformed tracks were evaluated only up to DS×8 "
           "(~40 nm) in the Phase 4 tests. Points: point-level BA of the pooled out-of-fold predictions (n = 3,068 "
           "points); bars: 95 % 2 km block-bootstrap CIs (B = 10,000). Symbols vs the same model without "
           "downsampling: * significant by both McNemar (Cochran's Q gate, Holm) and the block bootstrap (Holm); "
           "ns not significant (no McNemar-only results occur in these families). All (b) panels share the same "
           "y-span (0.20 BA) so slopes are comparable; their y-offsets differ. Source: Phase 4 stats run stats_v01_20261119_183806 "
           "(tables_ch3.md F2/F2b, pairwise_F2/F2b.csv, ci_metrics.csv).")
    assert not (df.sig_vs_base == "mcnemar").any() and not (df.sig_vs_base == "boot").any()
    # CSV only (user decision, Phase 5): transformed tracks at DS×16/×32 exist in control_16 but were not
    # pre-specified in Phase 4 -> no CIs, no tests, not plotted. Values: row-level BA from control_16 cv_fold_metrics.
    cvm = pd.read_csv(D.RUN16 / "cv_fold_metrics.csv", encoding="utf-8")
    extra = []
    for base in ["LDA", "ICA", "MNF", "PCA"]:
        for n in [16, 32]:
            m = ds_label(n, base)
            g = cvm[(cvm.Dataset == m) & (cvm.Model == "RF Standard")]
            cv = g[g.eval_set == "cv_val"].balanced_accuracy
            assert len(cv) == 4 and (g.eval_set == "holdout").sum() == 1, m
            extra.append({"panel": "csv_only", "base": base, "model": m, "n_combine": n, "width_nm": WIDTH[n],
                          "row_BA_cv_mean": cv.mean(), "row_BA_cv_sd": cv.std(ddof=1),
                          "row_BA_holdout": float(g[g.eval_set == "holdout"].balanced_accuracy.iloc[0]),
                          "sig_vs_base": "not tested", "note": "not pre-specified in Phase 4; no CI; not plotted"})
    df = pd.concat([df.assign(note="plotted"), pd.DataFrame(extra)], ignore_index=True)
    p = S.save_fig(fig, D.FIG_ROOT / "ch3", FIG_ID, df, cap,
                   [D.STATS / "tables_ch3.md", D.STATS / "ci_metrics.csv", D.STATS / "pairwise_F2.csv",
                    D.STATS / "pairwise_F2b.csv"], __file__)
    print(p)


if __name__ == "__main__":
    main()
