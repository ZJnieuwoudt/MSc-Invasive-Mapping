"""Fig D1 (F39, Discussion): date confound — (a) Pinus recall by acquisition date (Raw, LDA; n rows / points) and
(b) mean 412-562 nm reflectance by date for Pinus and Eucalyptus; both with 95 % block-bootstrap CIs per date
(date_confound_ci_v01; same settings and resamples as Phase 4). Descriptive only, no tests."""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figdata_v01 as D  # noqa: E402
from common import figstyle_v01 as S  # noqa: E402

FIG_ID = "fig_D1_date_confound_v01"


def dlabel(d):
    d = str(d)
    return f"{int(d[6:])} {['Oct', 'Nov'][int(d[4:6]) - 10]}"


def main():
    S.apply_style()
    rec = D.read_csv(D.DATECI / "recall_by_date_ci.csv", dtype={"date": str})
    refl = D.read_csv(D.DATECI / "refl_by_date_ci.csv", dtype={"date": str})
    P = rec[(rec["class"] == "P")]
    dates = sorted(P[P.date != "ALL"].date.unique()) + ["ALL"]

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(S.FULL, 6.8 * S.CM), gridspec_kw={"width_ratios": [1.3, 1],
                                                                                  "wspace": 0.3})
    w = 0.36
    for k, (rep, lab, fc) in enumerate([(D.RAW, "Raw (369 bands)", "#A6A6A6"), ("LDA", "LDA (5)", S.INK)]):
        g = P[P.representation == rep].set_index("date").loc[dates]
        xs = np.array([i + (k - 0.5) * w + (0.35 if d == "ALL" else 0) for i, d in enumerate(dates)])
        ax.bar(xs, g.recall, width=w * 0.92, color=fc, lw=0, label=lab)
        ax.vlines(xs, g.ci_lo, g.ci_hi, color=S.INK_2 if rep == "LDA" else S.INK, lw=0.8, zorder=3)
        if rep == "LDA":   # whiskers over black bars: draw the part inside the bar in white
            ax.vlines(xs, g.ci_lo, np.minimum(g.ci_hi, g.recall), color="white", lw=0.8, zorder=4)
        for x, r in zip(xs, g.itertuples()):
            ax.text(x, r.ci_hi + 0.015, f"{r.recall:.2f}", ha="center", va="bottom", fontsize=5.4, color=S.INK)
    ax.axvline(len(dates) - 1 - 0.32, color=S.INK_3, lw=0.6)
    g = P[P.representation == D.RAW].set_index("date").loc[dates]
    ax.set_xticks([i + (0.35 if d == "ALL" else 0) for i, d in enumerate(dates)])
    ax.set_xticklabels([f"{'All dates' if d == 'ALL' else dlabel(d)}\n{r.n_rows} / {r.n_points}"
                        for d, r in zip(dates, g.itertuples())], fontsize=6.0)
    ax.set_xlabel("Flight date 2023  (n rows / points)")
    ax.set_ylabel("Pinus recall (rows, pooled OOF)")
    ax.set_ylim(0, 1.15)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.legend(loc="upper left", fontsize=6.3, handlelength=1.2)
    S.panel_label(ax, "a", x=-0.14, y=1.0)

    alld = sorted(refl.date.unique())
    for k, (cls, cid) in enumerate([("P", 0), ("E", 1)]):
        g = refl[refl["class"] == cls]
        xs = np.array([alld.index(d) + (k - 0.5) * 0.22 for d in g.date])
        one = (g.n_blocks == 1).values
        ci = ~one
        bx.vlines(xs[ci], g.ci_lo[ci], g.ci_hi[ci], color=S.CLASS_COLORS[cid], lw=1.0)
        bx.plot(xs[ci], g.mean_refl_412_565[ci], S.CLASS_MARKERS[cid], color=S.CLASS_COLORS[cid], ms=4.5,
                mec="white", mew=0.5, ls="")
        bx.plot(xs[one], g.mean_refl_412_565[one], S.CLASS_MARKERS[cid], mfc="white", mec=S.CLASS_COLORS[cid],
                ms=4.5, mew=1.0, ls="")
        for x, r in zip(xs, g.itertuples()):
            top = r.ci_hi if r.n_blocks > 1 else r.mean_refl_412_565 + 0.0006
            if cls == "P":
                bx.text(x - 0.1, r.mean_refl_412_565, f"{r.n_rows}", ha="right", va="center", fontsize=5.6,
                        color=S.INK_2)
            else:
                bx.text(x, top + 0.0006, f"{r.n_rows}", ha="center", va="bottom", fontsize=5.6, color=S.INK_2)
    bx.axvspan(alld.index("20231110") - 0.42, alld.index("20231110") + 0.42, color="#EFEFEF", lw=0, zorder=0)
    bx.set_xticks(range(len(alld)))
    bx.set_xticklabels([dlabel(d).replace(" ", "\n") for d in alld], fontsize=6.3)
    bx.set_xlim(-0.6, len(alld) - 0.4)
    bx.set_xlabel("Flight date 2023  (numbers: n rows)")
    bx.set_ylabel("Mean reflectance, 412–562 nm")
    bx.set_ylim(0, 0.042)
    bx.yaxis.set_major_locator(plt.MultipleLocator(0.01))
    bx.yaxis.set_major_formatter(plt.FormatStrFormatter("%.2f"))
    bx.grid(axis="y")
    bx.set_axisbelow(True)
    hs = [Line2D([], [], marker=S.CLASS_MARKERS[0], color=S.CLASS_COLORS[0], mec="white", ms=4.5, lw=1.0,
                 label="Pinus"),
          Line2D([], [], marker=S.CLASS_MARKERS[1], color=S.CLASS_COLORS[1], mec="white", ms=4.5, lw=1.0,
                 label="Eucalyptus"),
          Line2D([], [], marker="s", ls="", mfc="white", mec=S.INK_2, ms=4.5, label="one 2 km block: no CI")]
    bx.legend(handles=hs, loc="lower right", fontsize=6.3, handlelength=1.2, framealpha=1, facecolor="white",
              frameon=True, edgecolor="none")
    S.panel_label(bx, "b", x=-0.16, y=1.02)

    out = pd.concat([P.assign(panel="a"), refl.assign(panel="b")], ignore_index=True)
    p110 = P.set_index(["representation", "date"])
    oth = P[~P.date.isin(["20231110", "ALL"])]
    rr = {rep: (oth[oth.representation == rep].recall.min(), oth[oth.representation == rep].recall.max())
          for rep in [D.RAW, "LDA"]}

    def cis(rep, dt):
        r = p110.loc[(rep, dt)]
        return f"{r.recall:.2f} [{r.ci_lo:.2f}, {r.ci_hi:.2f}]"

    one_e = refl[(refl["class"] == "E") & (refl.n_blocks == 1)].date.map(dlabel).tolist()
    cap = ("Date confound between Pinus / Eucalyptus and the 2023-11-10 flight lines (descriptive, no tests; "
           "Discussion). (a) Pinus recall per flight date for the RF models on raw bands and on LDA (pooled "
           "out-of-fold predictions, row level, native resolution); right: all dates pooled. 642 of the 727 Pinus "
           f"rows (88 %) were acquired on 10 Nov; recall on that date is {cis(D.RAW, '20231110')} (Raw) and "
           f"{cis('LDA', '20231110')} (LDA), against {rr[D.RAW][0]:.3f}–{rr[D.RAW][1]:.3f} (Raw) and "
           f"{rr['LDA'][0]:.3f}–{rr['LDA'][1]:.3f} (LDA) on the three other dates (16–40 rows each). (b) Mean "
           "reflectance over the 31 canonical bands 412–562 nm per flight date for Pinus and Eucalyptus rows "
           "(numbers: rows per date); 10 Nov shaded. Whiskers in both panels: 95 % percentile CIs from the 2 km "
           "block bootstrap used in Phase 4 (B = 10,000, fold-stratified, SEED 42, the same resamples), computed per "
           "date; resamples without rows for a date are ignored (≤ 0.24 % for Pinus). Eucalyptus on "
           f"{', '.join(one_e)} comes from a single block, so no CI can be estimated (open symbols). Within-date SDs "
           "over rows are in the CSV. Pinus is darkest in the blue–green on 10 Nov. Same-class rows on different "
           "dates also lie in different 2 km blocks, so date and place cannot be separated here; the interpretation "
           "that the models partly learn the 10 Nov illumination / atmosphere signature as 'Pinus' is a "
           f"hypothesis. Source: {D.DATECI.name} (recall_by_date_ci.csv, refl_by_date_ci.csv; point estimates "
           "equal date_confound_v01_20261119_183935).")
    p = S.save_fig(fig, D.FIG_ROOT / "discussion", FIG_ID, out, cap,
                   [D.DATECI / "recall_by_date_ci.csv", D.DATECI / "refl_by_date_ci.csv"], __file__)
    print(p)


if __name__ == "__main__":
    main()
