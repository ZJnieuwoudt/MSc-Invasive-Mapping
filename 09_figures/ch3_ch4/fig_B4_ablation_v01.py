"""Fig B4 (F4): item h ablation — feature count vs point BA [95 % CI] for every ablation row that has Phase 4 CIs.
Connectors mark the 23 pre-specified F4 contrasts: solid black = significant by both tests, dashed grey = McNemar
only, faint dotted = not significant. Rows without Phase 4 CIs (r0.95/0.90 sensitivity, CHc top-k curve, PCA/LDA/MNF
Boruta / Top-10 which keep every feature) are omitted from the plot and listed in the CSV (D9)."""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figdata_v01 as D  # noqa: E402
from common import figstyle_v01 as S  # noqa: E402

FIG_ID = "fig_B4_ablation_v01"
# AB bands / PCA / LDA / ICA / MNF Standard are bit-identical to the Ch3 Raw / PCA / LDA / ICA / MNF models (checked in
# this script), and Phase 4 lists their CIs under the AB name where it exists, else under the Ch3 name.
CI_ALIAS = {"AB PCA": "PCA", "AB MNF": "MNF"}
STAGE = {"AB bands (369)": "bands", "AB CHa r0.99": "CH", "AB CHb r0.99": "CH", "AB CHc r0.99": "CH",
         "AB PCA": "components", "AB LDA": "components", "AB ICA": "components", "AB MNF": "components",
         "AB FE all": "components", "AB CHa r0.99+FE all": "CH+FE", "AB CHb r0.99+FE all": "CH+FE",
         "AB CHc r0.99+FE all": "CH+FE"}
SHORT = {"AB bands (369)": "bands", "AB CHa r0.99": "CHa", "AB CHb r0.99": "CHb", "AB CHc r0.99": "CHc",
         "AB PCA": "PCA", "AB LDA": "LDA", "AB ICA": "ICA", "AB MNF": "MNF", "AB FE all": "FE all",
         "AB CHa r0.99+FE all": "CHa+FE", "AB CHb r0.99+FE all": "CHb+FE", "AB CHc r0.99+FE all": "CHc+FE"}
CFG = {"RF Standard": ("", "o", S.INK, S.INK), "RF Boruta": (" [RF Boruta]", "o", "white", S.INK),
       "RF Top Features": (" [RF Top Features]", "^", S.INK_2, S.INK_2)}
XMULT = {"RF Standard": 1.0, "RF Boruta": 1.09, "RF Top Features": 1.0}
JITTER = {"AB CHa r0.99": 0.94, "AB CHb r0.99": 1.06, "AB CHa r0.99+FE all": 0.95, "AB CHb r0.99+FE all": 1.05}


def main():
    S.apply_style()
    abl = pd.read_csv(D.RUN16 / "ablation_table.csv", encoding="utf-8")
    ncol = "n model features (cv1/cv2/cv3/cv4/final)"
    rows = []
    for _, r in abl.iterrows():
        base, cfg = r.variant, r.config
        label = base + CFG[cfg][0]
        ci_name = label if base not in CI_ALIAS else CI_ALIAS[base] + CFG[cfg][0]
        try:
            est, lo, hi = D.ci(ci_name)
            has = True
        except KeyError:
            est = lo = hi = np.nan
            has = False
        nf = [int(v) for v in str(r[ncol]).split("/")]
        rows.append({"stage": r.stage, "base": base, "config": cfg, "model": label, "ci_source": ci_name if has else "",
                     "n_features_final": nf[-1], "n_features_range": f"{min(nf)}–{max(nf)}",
                     "point_BA": est, "ci_lo": lo, "ci_hi": hi, "plotted": has and r.stage != "sensitivity"})
    df = pd.DataFrame(rows)
    pw = D.pairwise("F4")
    assert len(pw) == 23

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(S.FULL, 8.0 * S.CM), gridspec_kw={"width_ratios": [1.25, 1],
                                                                                   "wspace": 0.62})
    P = df[df.plotted & (df.config == "RF Standard")].copy()
    P["x"] = [r.n_features_final * JITTER.get(r.base, 1.0) for r in P.itertuples()]
    pos = {r.model: (r.x, r.point_BA) for r in P.itertuples()}
    STY = {"both": dict(color=S.INK, lw=1.1, ls="-"), "mcnemar": dict(color=S.INK_3, lw=1.0, ls=(0, (3, 2))),
           "ns": dict(color="#C8C8C8", lw=0.7, ls=":")}
    cons = []
    sel = []
    for r in pw.itertuples():
        a, b = r.model_A, r.model_B
        m = D.sig_mark(pd.Series(r._asdict()))
        cons.append({"model_A": a, "model_B": b, "dBA": r.dBA, "dBA_ci_lo": r.dBA_ci_lo, "dBA_ci_hi": r.dBA_ci_hi,
                     "mcnemar_p_holm": r.mcnemar_p_holm, "boot_p_holm": r.boot_p_holm, "mark": m})
        if a in pos and b in pos:                      # (a) base-vs-base contrasts
            (xa, ya), (xb, yb) = pos[a], pos[b]
            ax.plot([xa, xb], [ya, yb], zorder=1, **STY[m])
        else:                                          # (b) selection vs Standard (A = selected, B = Standard)
            assert b in pos and a.startswith(b + " ["), (a, b)
            sel.append({"base": b, "cfg": "Boruta" if "Boruta" in a else "Top-10", "dBA": r.dBA,
                        "lo": r.dBA_ci_lo, "hi": r.dBA_ci_hi, "mark": m})
    for r in P.itertuples():
        ax.vlines(r.x, r.ci_lo, r.ci_hi, color=S.INK, lw=0.8, zorder=2)
        ax.plot(r.x, r.point_BA, "o", color=S.INK, ms=4.2, zorder=3)
    LBL_OFF = {"bands": (-5, 9), "CHa": (-5, 0), "CHb": (5, 0), "CHc": (5, -3), "PCA": (5, 0), "LDA": (5, -6),
               "ICA": (5, 0), "MNF": (5, 0), "FE all": (-5, 0), "CHa+FE": None, "CHb+FE": (6, 9),
               "CHc+FE": (5, -9)}
    TEXT = {"CHb+FE": "CHa+FE, CHb+FE"}
    for r in P.itertuples():
        s = SHORT[r.base]
        if LBL_OFF[s] is None:
            continue
        dx, dy = LBL_OFF[s]
        ax.annotate(TEXT.get(s, s), (r.x, r.point_BA), xytext=(dx, dy), textcoords="offset points", fontsize=6.5,
                    ha="left" if dx >= 0 else "right", va="center", color=S.INK)
    ax.set_xscale("log")
    ax.set_xticks([5, 13, 30, 57, 100, 369])
    ax.set_xticklabels(["5", "13", "30", "57", "100", "369"])
    ax.minorticks_off()
    ax.set_xlim(3.3, 560)
    ax.set_ylim(0.55, 0.9)
    ax.set_xlabel("Number of model features (final fit)")
    ax.set_ylabel("Balanced accuracy (point, pooled OOF)")
    ax.grid(axis="y")
    ax.set_axisbelow(True)
    ax.set_title("RF Standard on each feature set", loc="left", fontsize=7.5, pad=6)
    S.panel_label(ax, "a", x=-0.17, y=1.0)
    hs = [Line2D([], [], color=S.INK, lw=1.1, label="significant (both tests)"),
          Line2D([], [], color=S.INK_3, lw=1.0, ls=(0, (3, 2)), label="McNemar only"),
          Line2D([], [], color="#C8C8C8", lw=0.7, ls=":", label="not significant")]
    ax.legend(handles=hs, loc="lower right", fontsize=6.5, handlelength=2.4, title="F4 contrast", alignment="left")

    # (b) selection effect, paired ΔBA (selected − Standard) with bootstrap CI
    sd = pd.DataFrame(sel)
    order = ["AB bands (369)", "AB CHa r0.99", "AB CHb r0.99", "AB CHc r0.99", "AB ICA", "AB FE all",
             "AB CHa r0.99+FE all", "AB CHb r0.99+FE all", "AB CHc r0.99+FE all"]
    ylab, yk = [], 0
    for base in order:
        for cfg in ["Boruta", "Top-10"]:
            g = sd[(sd.base == base) & (sd.cfg == cfg)]
            if g.empty:
                continue
            r = g.iloc[0]
            y = -yk
            col = S.INK if r["mark"] == "both" else (S.INK_3 if r["mark"] == "mcnemar" else S.INK_2)
            bx.hlines(y, r.lo, r.hi, color=col, lw=1.1)
            bx.plot(r.dBA, y, "o" if cfg == "Boruta" else "^", mfc="white" if cfg == "Boruta" else col, mec=col,
                    ms=4.2, mew=0.9)
            if r["mark"] != "ns":
                bx.text(r.hi + 0.004, y, "*" if r["mark"] == "both" else "(*)", va="center", ha="left", fontsize=7)
            nf = int(df[(df.base == base) & (df.config == "RF Standard")].n_features_final.iloc[0])
            ylab.append((y, f"{SHORT[base]} ({nf}) + {cfg}"))
            yk += 1
        yk += 0.4
    bx.axvline(0, color=S.INK_3, lw=0.6)
    bx.set_yticks([y for y, _ in ylab])
    bx.set_yticklabels([s for _, s in ylab], fontsize=6.5)
    bx.tick_params(axis="y", length=0)
    bx.set_xlabel("ΔBA, selected − RF Standard")
    bx.set_xlim(-0.13, 0.03)
    bx.grid(axis="x")
    bx.set_axisbelow(True)
    bx.set_title("Feature selection (paired ΔBA, 95 % CI)", loc="left", fontsize=7.5, pad=6)
    S.panel_label(bx, "b", x=-0.62, y=1.0)
    hb = [Line2D([], [], marker="o", ls="", mfc="white", mec=S.INK, label="Boruta"),
          Line2D([], [], marker="^", ls="", mfc=S.INK, mec=S.INK, label="Top-10")]
    bx.legend(handles=hb, loc="lower left", fontsize=6.5)

    out = pd.concat([df.assign(kind="row"), pd.DataFrame(cons).assign(kind="contrast")], ignore_index=True)
    n_plot = int(df.plotted.sum())
    cap = (f"Item h ablation (F4). (a) Number of model features vs balanced accuracy (BA) of RF Standard on the 12 "
           f"feature sets: all 369 bands; collinearity-handled bands at r = 0.99 (CHa merged runs, CHb centre band "
           f"of each run, CHc greedy filter); PCA, LDA, ICA, MNF components; FE all (PCA + LDA + ICA + MNF, 44 "
           f"features); and CH + FE all. Points: point-level BA of the pooled out-of-fold predictions (n = 3,068 "
           f"points); bars: 95 % 2 km block-bootstrap CIs (B = 10,000). CHa/CHb and CHa+FE/CHb+FE are offset "
           f"horizontally (same feature count). Connectors: the 8 base-vs-base F4 contrasts. (b) The 15 "
           f"feature-selection contrasts as paired differences (selected − Standard) with 95 % block-bootstrap CIs; "
           f"Boruta on 6 bases, Top-10 on 9 bases. In both panels, Holm over all 23 F4 contrasts (no Q gate): "
           f"* / solid = significant by McNemar and the bootstrap; (*) / dashed = McNemar only (bands vs CHc, and FE "
           f"all vs LDA, which is significant by both tests in the F1 family); dotted / no symbol = not significant. "
           f"Feature counts are those of the final fit (CHc and Boruta vary slightly across fits; ranges in the "
           f"CSV). Rows without Phase 4 CIs (r = 0.95/0.90 sensitivity rows, the CHc top-k curve, and PCA/LDA/MNF "
           f"with Boruta/Top-10, which keep every feature) are listed in the CSV only. Source: control_16 "
           f"ablation_table.csv; Phase 4 stats run stats_v01_20261119_183806 (ci_metrics.csv, pairwise_F4.csv).")
    p = S.save_fig(fig, D.FIG_ROOT / "ch3", FIG_ID, out, cap,
                   [D.RUN16 / "ablation_table.csv", D.STATS / "ci_metrics.csv", D.STATS / "pairwise_F4.csv"], __file__)
    print(p)


if __name__ == "__main__":
    main()
