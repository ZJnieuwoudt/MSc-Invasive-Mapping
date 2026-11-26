"""Fig C2 (F6): sensors at their natural pixel size (all_valid). Point BA [95 % CI] + letters; fold mean ± SD."""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figdata_v01 as D  # noqa: E402
from common import figstyle_v01 as S  # noqa: E402

FIG_ID = "fig_C2_sensors_natural_v01"
MODELS = [("LDA @ native", "AVIRIS-NG LDA, native"), (f"{D.RAW} @ native", "AVIRIS-NG bands, native"),
          ("SIM S2A-MSI (10) @ 20m", "S2A (10), 20 m"), ("SIM EnMAP (215) @ 30m", "EnMAP, 30 m"),
          ("SIM S2A-MSI 10m (4) @ 10m", "S2A 10 m (4), 10 m")]


def f6(variant):
    secs = D.md_sections(D.STATS / "tables_ch4.md")
    key = [k for k in secs if k.startswith("F6") and f"`{variant}`" in k]
    assert len(key) == 1
    return secs[key[0]][0].set_index("Model")


def main():
    S.apply_style()
    rows, nchk = [], 0
    for variant in ["all_valid", "excl_native_coarser"]:
        t = f6(variant)
        pw = D.pairwise("F6")
        pw = pw[pw.variant == variant]
        lm = {m: t.loc[D.short(m), "Letters (McNemar)"] for m, _ in MODELS}
        lb = {m: t.loc[D.short(m), "Letters (boot BA)"] for m, _ in MODELS}
        for L, col in ((lm, "sig_mcnemar"), (lb, "sig_boot")):
            ok, n = D.check_letters(L, pw, col)
            assert ok
            nchk += n
        for m, lab in MODELS:
            est, lo, hi = D.ci(m, rowset=f"F6:{variant}")
            fm, fsd = D.parse_mean_sd(t.loc[D.short(m), "CV BA mean ± SD (rows, cv1–4)"])
            rows.append({"variant": variant, "model": m, "label": lab, "point_BA": est, "ci_lo": lo, "ci_hi": hi,
                         "fold_mean_BA_rows": fm, "fold_sd_BA_rows": fsd, "letters_mcnemar": lm[m],
                         "letters_boot": lb[m]})
    df = pd.DataFrame(rows)
    g = df[df.variant == "all_valid"].reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(S.SINGLE, 5.6 * S.CM))
    y = list(range(len(g)))[::-1]
    for yi, r in zip(y, g.itertuples()):
        ax.plot([r.ci_lo, r.ci_hi], [yi + 0.12] * 2, color=S.INK, lw=1.2)
        ax.plot(r.point_BA, yi + 0.12, "o", color=S.INK, ms=4.5)
        ax.plot([r.fold_mean_BA_rows - r.fold_sd_BA_rows, r.fold_mean_BA_rows + r.fold_sd_BA_rows],
                [yi - 0.18] * 2, color=S.INK_3, lw=1.0)
        ax.plot(r.fold_mean_BA_rows, yi - 0.18, "D", mfc="white", mec=S.INK_3, ms=3.5, mew=0.9)
        s = r.letters_mcnemar if r.letters_mcnemar == r.letters_boot else f"{r.letters_mcnemar} ({r.letters_boot})"
        ax.text(0.985, yi + 0.12, s, transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=7)
    ax.text(0.985, len(g) - 0.45, "Letters", transform=ax.get_yaxis_transform(), ha="right", va="bottom",
            fontsize=6.5, color=S.INK_2)
    ax.set_yticks(y)
    ax.set_yticklabels(g.label)
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(-0.6, len(g) - 0.4)
    ax.set_xlim(0.6, 0.94)
    ax.set_xlabel("Balanced accuracy")
    ax.grid(axis="x")
    ax.set_axisbelow(True)
    h1 = ax.plot([], [], "o-", color=S.INK, ms=4, lw=1.2, label="Point BA, pooled OOF [95 % CI]")[0]
    h2 = ax.plot([], [], "D-", color=S.INK_3, mfc="white", ms=3.5, lw=1.0, label="Row BA, CV fold mean ± SD")[0]
    ax.legend(handles=[h1, h2], loc="upper center", bbox_to_anchor=(0.3, -0.2), ncol=1, handlelength=1.6)

    x = df[df.variant == "excl_native_coarser"].set_index("model")
    cap = ("Each simulated sensor at its natural pixel size, compared with AVIRIS-NG at native resolution (≈ 5 m): "
           "Sentinel-2A 10 bands at 20 m, EnMAP at 30 m, the four Sentinel-2A 10 m bands at 10 m, and the AVIRIS-NG "
           "spectrum as bands and as LDA. Black: point-level BA of the pooled out-of-fold predictions on the common "
           "row set of variant all_valid (5,897 rows / 3,067 points) with 95 % 2 km block-bootstrap CIs "
           "(B = 10,000). Grey: row-level BA, CV fold mean ± SD (cv1–4). Letters: McNemar (Cochran's Q gate, Holm "
           "over 10 pairs); bootstrap-BA letters in brackets where they differ (EnMAP @ 30 m vs AVIRIS-NG bands and "
           "S2A 10 m @ 10 m vs S2A (10) @ 20 m are significant by McNemar only). Excluding rows whose native pixel "
           "is ≥ 10 m (variant excl_native_coarser) the S2A 10 m vs S2A (10) contrast becomes significant by both "
           f"tests (letters there: {'; '.join(f'{x.loc[m, 'label']} {x.loc[m, 'letters_mcnemar']}' + (f' ({x.loc[m, 'letters_boot']})' if x.loc[m, 'letters_boot'] != x.loc[m, 'letters_mcnemar'] else '') for m, _ in MODELS)}; values in the CSV). "
           f"Source: Phase 4 stats run stats_v01_20261119_183806 (tables_ch4.md F6, ci_metrics.csv; letters "
           f"cross-checked against pairwise_F6.csv, {nchk} checks).")
    p = S.save_fig(fig, D.FIG_ROOT / "ch4", FIG_ID, df, cap,
                   [D.STATS / "tables_ch4.md", D.STATS / "ci_metrics.csv", D.STATS / "pairwise_F6.csv"], __file__)
    print(p)


if __name__ == "__main__":
    main()
