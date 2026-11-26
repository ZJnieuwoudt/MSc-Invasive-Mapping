"""Fig C4 (F7): MNF denoising, variant B (refit RF on denoised spectra) — point BA [95 % CI] vs k on an evenly spaced
categorical axis, with Raw native and Raw 10 m reference bands; * / *ᴹ / ns vs Raw native from pairwise_F7."""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figdata_v01 as D  # noqa: E402
from common import figstyle_v01 as S  # noqa: E402

FIG_ID = "fig_C4_mnf_denoise_v01"
KS = [5, 10, 20, 40, 108]
SYM = {"both": "*", "mcnemar": "(*)", "boot": "*ᴮ", "ns": "ns"}


def main():
    S.apply_style()
    pw = D.pairwise("F7")
    t = D.table(D.STATS / "tables_ch4.md", "F7").set_index("Model")
    rows = []
    for k in KS:
        m = f"MNF-denoise B k={k}"
        est, lo, hi = D.ci(m)
        r = pw[(pw.model_A == D.RAW) & (pw.model_B == m)]
        assert len(r) == 1
        mark = D.sig_mark(r.iloc[0])
        tr = t.loc[m]
        assert (tr["McNemar"] == "✱") == bool(r.iloc[0].sig_mcnemar) and (tr["boot"] == "✱") == bool(r.iloc[0].sig_boot)
        rows.append({"k": k, "model": m, "point_BA": est, "ci_lo": lo, "ci_hi": hi, "vs_raw_native": mark,
                     "dBA_vs_raw": -r.iloc[0].dBA, "dBA_ci_lo": -r.iloc[0].dBA_ci_hi, "dBA_ci_hi": -r.iloc[0].dBA_ci_lo})
    df = pd.DataFrame(rows)
    refs = {"Raw, native": D.ci(D.RAW), "Raw, 10 m": D.ci(f"{D.RAW} @ 10m", rowset="F5:all_valid")}

    fig, ax = plt.subplots(figsize=(S.SINGLE, 6.0 * S.CM))
    x = range(len(KS))
    hs = []
    for (lab, (e, lo, hi)), sty in zip(refs.items(), [dict(color="#9A9A9A", ls="-"), dict(color="#9A9A9A", ls="--")]):
        nat = lab.endswith("native")
        ax.axhspan(lo, hi, facecolor="#EFEFEF" if nat else "none", lw=0, zorder=0,
                   hatch=None if nat else "..", edgecolor="#DADADA")
        ax.axhline(e, lw=0.9, zorder=1, **sty)
        hs.append((plt.Rectangle((0, 0), 1, 1, facecolor="#EFEFEF" if nat else "none", hatch=None if nat else "..",
                                 edgecolor="#DADADA", lw=0),
                   plt.Line2D([], [], lw=0.9, **sty)))
    ax.legend([tuple(h) for h in hs], [f"{k}: {v[0]:.3f} [95 % CI]" for k, v in refs.items()], loc="lower right",
              fontsize=6.2, handlelength=2.2)
    ax.vlines(x, df.ci_lo, df.ci_hi, color=S.INK, lw=1.1, zorder=3)
    ax.plot(x, df.point_BA, "-o", color=S.INK, ms=4.2, lw=0.9, mec="white", mew=0.5, zorder=4)
    for xi, r in zip(x, df.itertuples()):
        ax.text(xi, r.ci_lo - 0.004, SYM[r.vs_raw_native], ha="center", va="top", fontsize=6.5,
                color=S.INK if r.vs_raw_native != "ns" else S.INK_3)
    ax.set_xticks(list(x))
    ax.set_xticklabels([str(k) for k in KS])
    ax.set_xlim(-0.45, 4.55)
    ax.set_ylim(0.64, 0.83)
    ax.set_xlabel("MNF components kept, k (of 369)")
    ax.set_ylabel("Balanced accuracy (point)")
    ax.grid(axis="y")
    ax.set_axisbelow(True)

    out = pd.concat([df, pd.DataFrame([{"model": k, "point_BA": v[0], "ci_lo": v[1], "ci_hi": v[2]}
                                       for k, v in refs.items()])], ignore_index=True)
    cap = ("MNF denoising before classification (variant B: spectra reconstructed from the first k MNF components of "
           "each fit's training rows, RF refitted on the denoised 369 bands; Phase 3 task 2). Points: point-level "
           "balanced accuracy of the pooled out-of-fold predictions (n = 3,068 points) with 95 % 2 km "
           "block-bootstrap CIs (B = 10,000); k is shown on an evenly spaced axis. Reference: RF on raw bands at "
           "native resolution (solid line, grey band = 95 % CI; same 3,068 points) and at 10 m pixels (dashed "
           "line, dotted band; Chapter 4 F5 row set, 3,066 points). Symbols below each point compare it with Raw "
           "native (F7, Cochran's Q gate, Holm over 5): ns = not significant; (*) = significant by McNemar only "
           "(k = 5, ΔBA −0.028), not by the block bootstrap. Denoising does not improve accuracy at any k. Source: "
           "Phase 4 stats run stats_v01_20261119_183806 (tables_ch4.md F7, pairwise_F7.csv, ci_metrics.csv); "
           "predictions from mnf_denoise_v01_20261119_172046.")
    p = S.save_fig(fig, D.FIG_ROOT / "ch4", FIG_ID, out, cap,
                   [D.STATS / "tables_ch4.md", D.STATS / "pairwise_F7.csv", D.STATS / "ci_metrics.csv"], __file__)
    print(p)
    print(df)


if __name__ == "__main__":
    main()
