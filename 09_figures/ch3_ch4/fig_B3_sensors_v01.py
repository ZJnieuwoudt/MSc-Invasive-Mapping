"""Fig B3 (F3a, F3b): simulated sensors at native resolution. (a) RF on bands; (b) with LDA. Point BA + CI + letters."""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figdata_v01 as D  # noqa: E402
from common import figstyle_v01 as S  # noqa: E402

FIG_ID = "fig_B3_sensors_v01"
PANELS = {
    "a": ("F3a", "F3a — Sensors on bands", "RF on bands",
          [(D.RAW, "AVIRIS-NG (369)"), ("SIM EnMAP (215)", "EnMAP (215)"), ("SIM S2A-MSI (10)", "S2A (10)"),
           ("SIM S2A-MSI 10m (4)", "S2A 10 m (4)")]),
    "b": ("F3b", "F3b — Sensors + LDA", "LDA on sensor bands",
          [("LDA", "AVIRIS-NG (369)"), ("SIM LDA+EnMAP (215)", "EnMAP (215)"), ("SIM LDA+S2A-MSI (10)", "S2A (10)"),
           ("SIM LDA+S2A-MSI 10m (4)", "S2A 10 m (4)")]),
}


def main():
    S.apply_style()
    rows, npairs = [], 0
    for panel, (fam, head, _, models) in PANELS.items():
        t = D.table(D.STATS / "tables_ch3.md", head).set_index("Model")
        pw = D.pairwise(fam)
        lm = {m: t.loc[D.short(m), "Letters (McNemar)"] for m, _ in models}
        lb = {m: t.loc[D.short(m), "Letters (boot BA)"] for m, _ in models}
        for L, col in ((lm, "sig_mcnemar"), (lb, "sig_boot")):
            ok, n = D.check_letters(L, pw, col)
            assert ok, f"{fam}: letters vs pairwise"
            npairs += n
        for m, lab in models:
            est, lo, hi = D.ci(m)
            fm, fsd = D.parse_mean_sd(t.loc[D.short(m), "CV BA mean ± SD (rows, cv1–4)"])
            rows.append({"panel": panel, "family": fam, "model": m, "label": lab, "point_BA": est, "ci_lo": lo,
                         "ci_hi": hi, "fold_mean_BA_rows": fm, "fold_sd_BA_rows": fsd,
                         "letters_mcnemar": lm[m], "letters_boot": lb[m]})
    df = pd.DataFrame(rows)

    fig, axs = plt.subplots(1, 2, figsize=(S.FULL, 5.0 * S.CM), sharex=True, gridspec_kw={"wspace": 0.55})
    for ax, (panel, (fam, _, title, models)) in zip(axs, PANELS.items()):
        g = df[df.panel == panel].reset_index(drop=True)
        y = list(range(len(g)))[::-1]
        for yi, r in zip(y, g.itertuples()):
            ax.plot([r.ci_lo, r.ci_hi], [yi + 0.12] * 2, color=S.INK, lw=1.2)
            ax.plot(r.point_BA, yi + 0.12, "o", color=S.INK, ms=4.5)
            ax.plot([r.fold_mean_BA_rows - r.fold_sd_BA_rows, r.fold_mean_BA_rows + r.fold_sd_BA_rows],
                    [yi - 0.18] * 2, color=S.INK_3, lw=1.0)
            ax.plot(r.fold_mean_BA_rows, yi - 0.18, "D", mfc="white", mec=S.INK_3, ms=3.5, mew=0.9)
            lab = r.letters_mcnemar if r.letters_mcnemar == r.letters_boot else f"{r.letters_mcnemar} ({r.letters_boot})"
            ax.text(1.0, yi + 0.12, lab, transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=7)
        ax.set_yticks(y)
        ax.set_yticklabels(g.label)
        ax.tick_params(axis="y", length=0)
        ax.set_ylim(-0.6, len(g) - 0.4)
        ax.set_xlim(0.55, 0.92)
        ax.grid(axis="x")
        ax.set_axisbelow(True)
        ax.set_xlabel("Balanced accuracy")
        ax.set_title(title, loc="left", fontsize=7.5, pad=6)
        S.panel_label(ax, panel, x=-0.42, y=1.0)
    h1 = axs[0].plot([], [], "o-", color=S.INK, ms=4, lw=1.2, label="Point BA, pooled OOF [95 % CI]")[0]
    h2 = axs[0].plot([], [], "D-", color=S.INK_3, mfc="white", ms=3.5, lw=1.0, label="Row BA, CV fold mean ± SD")[0]
    fig.legend(handles=[h1, h2], loc="lower center", bbox_to_anchor=(0.5, -0.17), ncol=2, handlelength=1.6)

    cap = ("Simulated multispectral / spaceborne-hyperspectral band sets at native resolution, compared with the full "
           "AVIRIS-NG spectrum (369 bands). (a) RF on the band set; (b) LDA fitted on the band set, then RF. Band sets "
           "were simulated with sensor spectral response functions (common/spectral_sensor_v01.py): EnMAP (215 "
           "bands), Sentinel-2A MSI (10 bands, B2–B12 without B1/B9/B10) and its four 10 m bands (B2, B3, B4, B8). "
           "Black: point-level BA of the pooled out-of-fold predictions (n = 3,068 points) with 95 % 2 km "
           "block-bootstrap CIs (B = 10,000). Grey: row-level BA, CV fold mean ± SD (cv1–4). Letters: models sharing "
           "a letter are not significantly different (McNemar, Cochran's Q gate, Holm within the panel); McNemar and "
           "bootstrap letters agree in both panels. Source: Phase 4 stats run stats_v01_20261119_183806 "
           "(tables_ch3.md F3a/F3b, ci_metrics.csv; letters cross-checked against pairwise_F3a/F3b.csv).")
    p = S.save_fig(fig, D.FIG_ROOT / "ch3", FIG_ID, df, cap,
                   [D.STATS / "tables_ch3.md", D.STATS / "ci_metrics.csv", D.STATS / "pairwise_F3a.csv",
                    D.STATS / "pairwise_F3b.csv"], __file__)
    print(p)


if __name__ == "__main__":
    main()
