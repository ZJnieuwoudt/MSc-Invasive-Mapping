"""Fig C1 (F5): BA vs spatial resolution (native, 10, 20, 30, 60 m) for the 9 Chapter 4 models, variant all_valid.
Point BA [95 % block-bootstrap CI] + within-model letters (McNemar; bootstrap in brackets where different).
v02 (2026-11-26): all nine panels share one y-axis (0.50-0.95, ticks 0.5-0.9; labels on the left column only);
Sentinel-2 panel titles spelled out. Data, letters and styling as v01."""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figdata_v01 as D  # noqa: E402
from common import figstyle_v01 as S  # noqa: E402

FIG_ID = "fig_C1_resolution_v02"
RES = ["native", "10m", "20m", "30m", "60m"]
RES_LBL = ["native", "10", "20", "30", "60"]
REPS = [(D.RAW, "Raw (369 bands)"), ("PCA", "PCA (4)"), ("LDA", "LDA (5)"), ("ICA", "ICA (30)"), ("MNF", "MNF (5)"),
        ("AB FE all", "FE all (44)"), ("SIM S2A-MSI (10)", "Sentinel-2 MSI (10 bands)"), ("SIM S2A-MSI 10m (4)", "Sentinel-2 MSI 10 m (4 bands)"),
        ("SIM EnMAP (215)", "EnMAP (215 bands)")]


def f5_table(variant):
    secs = D.md_sections(D.STATS / "tables_ch4.md")
    key = [k for k in secs if k.startswith("F5 — Resolution per representation") and f"`{variant}`" in k]
    assert len(key) == 1, key
    return secs[key[0]][0].set_index("Representation")


def collect(variant):
    t = f5_table(variant)
    pw = D.pairwise("F5")
    pw = pw[pw.variant == variant]
    rows, npairs = [], 0
    for rep, lab in REPS:
        lm, lb = {}, {}
        for res in RES:
            est, lo, hi, a, b = D.parse_f5_cell(t.loc[D.short(rep), res])
            e2, l2, h2 = D.ci(f"{rep} @ {res}", rowset=f"F5:{variant}")
            assert abs(round(e2, 3) - est) < 1e-9 and abs(round(l2, 3) - lo) < 1e-9 and abs(round(h2, 3) - hi) < 1e-9
            lm[f"{rep} @ {res}"], lb[f"{rep} @ {res}"] = a, b
            rows.append({"variant": variant, "model": rep, "label": lab, "resolution": res, "point_BA": e2,
                         "ci_lo": l2, "ci_hi": h2, "letters_mcnemar": a, "letters_boot": b,
                         "n_points": int(t.loc[D.short(rep), "n points"])})
        sub = pw[pw.subfamily == rep]
        assert len(sub) == 10
        for L, col in ((lm, "sig_mcnemar"), (lb, "sig_boot")):
            ok, n = D.check_letters(L, sub, col)
            assert ok, f"F5 {variant} {rep}: letters vs pairwise"
            npairs += n
    return pd.DataFrame(rows), npairs


def main():
    S.apply_style()
    df, npairs = collect("all_valid")
    dfx, npx = collect("excl_native_coarser")
    fig, axs = plt.subplots(3, 3, figsize=(S.FULL, 15.0 * S.CM), sharex=True, sharey=True, gridspec_kw={"hspace": 0.42,
                                                                                            "wspace": 0.28})
    for ax, (rep, lab) in zip(axs.flat, REPS):
        g = df[df.model == rep].set_index("resolution").loc[RES]
        x = range(len(RES))
        ax.plot(x, g.point_BA, "-", color=S.INK, lw=0.9, zorder=2)
        ax.vlines(x, g.ci_lo, g.ci_hi, color=S.INK, lw=1.0, zorder=2)
        ax.plot(x, g.point_BA, "o", color=S.INK, ms=3.8, mec="white", mew=0.5, zorder=3)
        ax.set_ylim(0.50, 0.95)                              # v02: one shared y-axis for all panels
        for xi, r in zip(x, g.itertuples()):
            s = r.letters_mcnemar if r.letters_mcnemar == r.letters_boot else f"{r.letters_mcnemar}\n({r.letters_boot})"
            ax.text(xi, r.ci_hi + 0.006, s, ha="center", va="bottom", fontsize=6, color=S.INK, linespacing=0.95)
        ax.set_title(lab, fontsize=7.5, loc="left", pad=3)
        ax.set_xticks(list(x))
        ax.set_xticklabels(RES_LBL)
        ax.set_xlim(-0.5, 4.5)
        ax.grid(axis="y")
        ax.set_axisbelow(True)
        ax.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9])
        ax.yaxis.set_major_formatter(plt.FormatStrFormatter("%.1f"))
    for ax in axs[:, 0]:
        ax.set_ylabel("Balanced accuracy")
    for ax in axs[-1, :]:
        ax.set_xlabel("Pixel size (m)")

    out = pd.concat([df, dfx], ignore_index=True)
    cap = (f"Balanced accuracy (BA) against pixel size for the nine Chapter 4 models (final-fit / per-fold RF "
           f"Pipelines applied to the image cubes; native ≈ 5 m, median 5.3 m, range 1.8–11.6 m; coarser pixels are "
           f"area-weighted averages on a grid anchored at each cube's corner). Points: point-level BA of the pooled "
           f"out-of-fold predictions on the common row set of variant all_valid (5,883 rows / 3,066 points; rows "
           f"invalid at any resolution dropped for every resolution); bars: 95 % 2 km block-bootstrap CIs "
           f"(B = 10,000). Letters compare resolutions within a model (McNemar on point correctness, Cochran's Q gate, "
           f"Holm over the 10 pairs); bootstrap-BA letters in brackets where they differ. All panels share one "
           f"y-axis (BA 0.50–0.95) so levels and slopes are directly comparable. At 10 m, rows in the 17 cubes whose native pixel is ≥ 10 m use "
           f"the native pixel (native_coarser_than_target); excluding them (variant excl_native_coarser, 5,352 rows / "
           f"2,907 points) gives the same pattern, except that Raw native vs 30 m becomes significant by McNemar only "
           f"(values for both variants in the CSV). Source: Phase 4 stats run stats_v01_20261119_183806 "
           f"(tables_ch4.md F5, ci_metrics.csv; letters cross-checked against pairwise_F5.csv, {npairs + npx} "
           f"letter–pair checks).")
    p = S.save_fig(fig, D.FIG_ROOT / "ch4", FIG_ID, out, cap,
                   [D.STATS / "tables_ch4.md", D.STATS / "ci_metrics.csv", D.STATS / "pairwise_F5.csv"], __file__)
    print(p)


if __name__ == "__main__":
    main()
