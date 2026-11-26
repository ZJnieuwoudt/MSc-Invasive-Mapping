"""Fig A2 (RQ1): component spectra by wavelength. Main figure = structure correlations (r between each band and the
component score, all 5,911 ok rows); appendix figure (A2b) = raw coefficients (LDA scalings, MNF / PCA component
vectors, ICA unmixing rows). Columns LDA 1-5, MNF 1-5, PCA 1-4, top-4 ICA of AB FE all (final-fit Gini).
Final fit in black; the four CV fits in light grey (signs aligned to the final fit); ICA final fit only."""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figdata_v01 as D  # noqa: E402
from common import figstyle_v01 as S  # noqa: E402

KINDS = ["LDA", "MNF", "PCA", "ICA"]
TITLES = {"LDA": "LDA (shrinkage)", "MNF": "MNF", "PCA": "PCA", "ICA": "ICA in FE all (top 4)"}


def load(which):
    meta = json.loads((D.ICAS / "run_metadata.json").read_text(encoding="utf-8"))
    top_ica = meta["top4_final_gini"]
    if which == "r":
        a = D.read_csv(D.IMP / "structure_correlations.csv")
        b = D.read_csv(D.ICAS / "ica_structure_correlations.csv")
        val = "r"
    else:
        a = D.read_csv(D.IMP / "coefficients.csv")
        b = D.read_csv(D.ICAS / "ica_coefficients.csv")
        val = "coef"
    a = a[a.kind != "ICA"]
    b = b[b.component.isin(top_ica)]
    return pd.concat([a, b]), val, top_ica


def build(which, fig_id, out_dir):
    S.apply_style()
    df, val, top_ica = load(which)
    gini = D.read_csv(D.ICAS / "ica_rank_final_gini.csv").set_index("feature")
    comps = {k: [f"{k}_{i}" for i in range(1, 6)] for k in ["LDA", "MNF"]}
    comps["PCA"] = [f"PCA_{i}" for i in range(1, 5)]
    comps["ICA"] = top_ica
    fig, axs = plt.subplots(5, 4, figsize=(S.FULL, 17.5 * S.CM), sharex=True,
                            sharey=(which == "r"), gridspec_kw={"hspace": 0.32, "wspace": 0.12 if which == "r" else 0.42})
    for j, k in enumerate(KINDS):
        for i in range(5):
            ax = axs[i, j]
            if i >= len(comps[k]):
                ax.axis("off")
                continue
            c = comps[k][i]
            g = df[(df.kind == k) & (df.component == c)]
            for f, gf in g.groupby("fit", sort=False):
                x, y = D.break_at_windows(gf.wavelength_nm.values, gf[val].values)
                if f == "final":
                    ax.plot(x, y, color=S.INK, lw=0.9, zorder=3)
                else:
                    ax.plot(x, y, color="#BDBDBD", lw=0.6, zorder=2)
            ax.axhline(0, color=S.INK_3, lw=0.4, zorder=1)
            S.wavelength_axis(ax, xlabel=(i == len(comps[k]) - 1 or i == 4), regions=False)
            ax.set_xticks([500, 1000, 1500, 2000, 2500])
            if i == len(comps[k]) - 1 and i < 4:
                ax.tick_params(labelbottom=True)
            if k in ("LDA", "MNF"):
                for o2 in S.O2_FEATURES_NM:
                    ax.axvline(o2, color=S.INK_2, lw=0.5, ls=(0, (1, 1)), zorder=1)
                ax.axvspan(*S.BLUE_END_NM, fill=False, hatch="//////", ec="#B0B0B0", lw=0, zorder=0)
            lab = c.replace("_", " ")
            if k == "ICA":
                lab += f"  (Gini rank {int(gini.loc[c, 'rank_final_gini'])})"
            ax.text(0.03, 0.95, lab, transform=ax.transAxes, ha="left", va="top", fontsize=6.5, color=S.INK,
                    bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none", alpha=0.8))
            if which == "r":
                ax.set_ylim(-1.05, 1.05)
                ax.set_yticks([-1, 0, 1])
            else:
                lim = np.nanmax(np.abs(g[val].values)) * 1.08
                ax.set_ylim(-lim, lim)
                ax.ticklabel_format(axis="y", style="sci", scilimits=(-2, 2))
                ax.yaxis.get_offset_text().set_fontsize(6)
            ax.tick_params(labelsize=6.5)
            if i == 0:
                ax.set_title(TITLES[k], fontsize=7.5, pad=4 if which == "r" else 12)
            if j == 0:
                ax.set_ylabel("r (band, score)" if which == "r" else "coefficient", fontsize=7)
            ax.set_xlabel("Wavelength (nm)" if ax.get_xlabel() else "", fontsize=7)
    # annotate the O2 / blue-end markers once
    ax0 = axs[0, 0]
    ax0.text(763, -0.98 if which == "r" else ax0.get_ylim()[0] * 0.92, "763", fontsize=5.5, color=S.INK_2,
             ha="center", va="bottom", bbox=dict(fc="white", ec="none", pad=0.3))
    ax0.text(1269, -0.98 if which == "r" else ax0.get_ylim()[0] * 0.92, "1269", fontsize=5.5, color=S.INK_2,
             ha="center", va="bottom", bbox=dict(fc="white", ec="none", pad=0.3))
    out = df.copy()
    out["quantity"] = "structure correlation r" if which == "r" else "coefficient"
    return fig, out


def caption(which):
    common = ("Columns: LDA discriminants 1–5 (eigen solver, shrinkage = auto), MNF components 1–5 (noise "
              "covariance common/mnf_noise_v01.npz), PCA components 1–4 (99 % variance), and the four ICA components "
              "of the AB FE all model with the highest final-fit Gini importance (ICA_2, ICA_4, ICA_1, ICA_21; rank "
              "in brackets). All transformers were fitted on the 369 canonical bands of each fit's balanced training "
              "rows (control_16). Black: final fit; grey: CV fits 1–4, sign-aligned to the final fit (sign of the "
              "correlation between the two fits' scores); ICA is shown for the final fit only, because its components "
              "are not identifiable across fits (Hungarian matching on score correlation: median |r| 0.79, minimum "
              "0.14). On the LDA and MNF columns, dotted lines mark the O₂ absorption features at 763 and 1269 nm and "
              "the hatched band marks the blue end (412–565 nm). Grey columns: removed water-absorption windows. "
              "Where the grey CV-fit curves depart from the final fit (e.g. MNF 3–5, LDA 4) the component is less "
              "stable across training sets. "
              f"Source: importance_v01 run {D.IMP.name} and ica_structure_v01 run {D.ICAS.name}.")
    if which == "r":
        return ("Component spectra by wavelength, as structure correlations: Pearson r between each band's "
                "reflectance and the component score over all 5,911 reference rows (all folds pooled), i.e. where in "
                "the spectrum each component 'looks'. " + common + " ICA sign: the largest |r| is positive.")
    return ("Raw component coefficients by wavelength (appendix to the structure-correlation figure): LDA "
            "scalings_ (the projection applied to the bands), MNF and PCA component vectors, and ICA unmixing rows "
            "(applied after centring). With 369 strongly correlated bands these coefficients alternate in sign from "
            "band to band and are not directly interpretable as spectral importance; the y-axis scale differs per "
            "panel. " + common)


def main():
    for which, fid in [("r", "fig_A2_component_spectra_v01"), ("coef", "fig_A2b_component_coefficients_v01")]:
        fig, out = build(which, fid, D.FIG_ROOT / "ch3")
        p = S.save_fig(fig, D.FIG_ROOT / "ch3", fid, out, caption(which),
                       [D.IMP / ("structure_correlations.csv" if which == "r" else "coefficients.csv"),
                        D.ICAS / ("ica_structure_correlations.csv" if which == "r" else "ica_coefficients.csv"),
                        D.ICAS / "ica_rank_final_gini.csv"], __file__)
        print(p)


if __name__ == "__main__":
    main()
