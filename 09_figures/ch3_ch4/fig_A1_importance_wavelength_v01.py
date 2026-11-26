"""Fig A1 (RQ1): RF importance by wavelength, Raw model (369 bands). (a) Gini; (b) single-band permutation;
(c) grouped permutation over contiguous 25 nm groups (top 5 ranked). All from importance_v01."""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figdata_v01 as D  # noqa: E402
from common import figstyle_v01 as S  # noqa: E402

FIG_ID = "fig_A1_importance_wavelength_v01"
N_TOP = 5


def main():
    S.apply_style()
    meta = json.loads((D.IMP / "run_metadata.json").read_text(encoding="utf-8"))
    assert all(g["pass"] for g in meta["gates"].values()) and not meta["smoke"]
    g = D.read_csv(D.IMP / "gini_raw_summary.csv")
    b = D.read_csv(D.IMP / "perm_band_summary.csv")
    q = D.read_csv(D.IMP / "perm_group_summary.csv").sort_values("group")
    wl = g.wavelength_nm.values

    fig, axs = plt.subplots(3, 1, figsize=(S.FULL, 13.5 * S.CM), sharex=True, gridspec_kw={"hspace": 0.38})
    # (a) Gini
    ax = axs[0]
    x, m, lo, hi, fin = D.break_at_windows(wl, g["mean"], g["mean"] - g["std"], g["mean"] + g["std"], g["final"])
    ax.fill_between(x, lo, hi, color="#CCCCCC", lw=0, label="mean ± SD, 5 fits")
    ax.plot(x, m, color=S.INK, lw=1.0, label="mean, 5 fits")
    ax.plot(x, fin, color=S.INK_2, lw=0.5, ls=(0, (2, 1)), label="final fit")
    ax.axhline(1 / 369, color=S.INK_3, lw=0.5, ls=":")
    ax.text(1000, 1 / 369 + 0.0002, "uniform (1/369)", fontsize=6, color=S.INK_3, ha="center", va="bottom")
    ax.set_ylabel("Gini importance")
    ax.set_ylim(0, None)
    S.wavelength_axis(ax, xlabel=False)
    ax.legend(loc="upper right", ncol=3, bbox_to_anchor=(1.0, 0.98))
    S.panel_label(ax, "a", x=-0.06, y=1.02)

    # (b) single-band permutation
    ax = axs[1]
    x, m, lo, hi = D.break_at_windows(wl, b["mean"], b["mean"] - b["std"], b["mean"] + b["std"])
    ax.fill_between(x, lo, hi, color="#CCCCCC", lw=0)
    ax.plot(x, m, color=S.INK, lw=0.9)
    ax.axhline(0, color=S.INK_2, lw=0.6)
    ax.set_ylabel("ΔBA, one band\npermuted")
    S.wavelength_axis(ax, xlabel=False, regions=False)
    S.panel_label(ax, "b", x=-0.06, y=1.02)

    # (c) grouped permutation (25 nm groups)
    ax = axs[2]
    top = set(q.sort_values("mean", ascending=False).group.iloc[:N_TOP])
    for r in q.itertuples():
        x0, x1 = r.wl_start_nm - 2.5, r.wl_end_nm + 2.5
        is_top = r.group in top
        ax.add_patch(plt.Rectangle((x0, min(0, r.mean)), x1 - x0, abs(r.mean), lw=0,
                                   color=S.INK if is_top else "#9A9A9A", zorder=2))
        ax.vlines((x0 + x1) / 2, r.mean - r.std, r.mean + r.std, color=S.INK_2 if not is_top else S.INK, lw=0.6,
                  zorder=3)
        if is_top:
            ax.text((x0 + x1) / 2, r.mean + r.std + 0.002, str(int(r.rank)), ha="center", va="bottom", fontsize=6.5,
                    fontweight="bold", color=S.INK)
    ax.axhline(0, color=S.INK_2, lw=0.6)
    ax.set_ylim(min(-0.012, (q["mean"] - q["std"]).min() - 0.002), (q["mean"] + q["std"]).max() + 0.01)
    ax.set_ylabel("ΔBA, 25 nm group\npermuted")
    S.wavelength_axis(ax, xlabel=True, regions=False)
    S.panel_label(ax, "c", x=-0.06, y=1.02)
    for a in axs:
        a.yaxis.set_label_coords(-0.075, 0.5)

    out = g.rename(columns={"mean": "gini_mean", "std": "gini_sd", "final": "gini_final"})[
        ["band", "wavelength_nm", "gini_mean", "gini_sd", "gini_final"]].merge(
        b.rename(columns={"mean": "perm_band_mean", "std": "perm_band_sd", "final": "perm_band_final"})[
            ["band", "perm_band_mean", "perm_band_sd", "perm_band_final"]], on="band")
    grp = D.read_csv(D.IMP / "groups_25nm.csv")
    gid = np.concatenate([[r.group] * r.n_bands for r in grp.itertuples()])
    out["group"] = gid
    out = out.merge(q.rename(columns={"mean": "perm_group_mean", "std": "perm_group_sd", "final": "perm_group_final",
                                      "rank": "perm_group_rank"})[["group", "wl_start_nm", "wl_end_nm",
                                                                    "perm_group_mean", "perm_group_sd",
                                                                    "perm_group_final", "perm_group_rank"]], on="group")
    topq = q.sort_values("mean", ascending=False).head(N_TOP)
    tops = "; ".join(f"{int(r.rank)}: {r.wl_start_nm:.0f}–{r.wl_end_nm:.0f} nm ({r.mean:.3f} ± {r.std:.3f})"
                     for r in topq.itertuples())
    cap = (f"Random-forest importance by wavelength for the RF Standard model on all 369 canonical AVIRIS-NG bands "
           f"(Raw). (a) Gini (mean decrease in impurity): mean ± SD over the five fits (CV folds 1–4 and the final "
           f"fit), final fit dashed; dotted line = uniform importance (1/369). (b) Permutation importance of single "
           f"bands: drop in row-level balanced accuracy (BA) when one band is permuted among each fit's own "
           f"out-of-fold rows (fold k for the fold-k model, the holdout for the final model; 1,055–1,274 rows per "
           f"fit), {meta['n_repeats']} permutations per fit, mean ± SD over the five fits. (c) The same, permuting all "
           f"bands of a contiguous 25 nm group jointly ({meta['n_groups']} groups of 3–6 bands that never cross a "
           f"removed window); bars span each group, whiskers ± SD over fits; the {N_TOP} highest groups are black "
           f"and ranked ({tops}). Mean − SD per rank: "
           f"{', '.join(f'{int(r.rank)}: {r.mean - r.std:+.4f}' for r in topq.itertuples())}; final-fit values: "
           f"{', '.join(f'{int(r.rank)}: {r.final:+.4f}' for r in topq.itertuples())}. Ranks 1–3 are consistent "
           f"across fits; ranks 4–5 are not (their ± SD range reaches about zero). Neighbouring bands are strongly correlated, so permuting one band leaves its "
           f"information in its neighbours and (b) understates the importance of contiguous regions (Strobl et al. "
           f"2008); (c) avoids most of this. Grey columns: removed water-absorption windows (1350–1424 and "
           f"1800–1979 nm). Source: importance_v01 run {D.IMP.name} (gates: per-fit Pipelines reproduce control_16 "
           f"out-of-fold probabilities exactly; final-fit Gini equals control_16 importance_by_wavelength.csv).")
    p = S.save_fig(fig, D.FIG_ROOT / "ch3", FIG_ID, out, cap,
                   [D.IMP / "gini_raw_summary.csv", D.IMP / "perm_band_summary.csv", D.IMP / "perm_group_summary.csv",
                    D.IMP / "groups_25nm.csv"], __file__)
    print(p)


if __name__ == "__main__":
    main()
