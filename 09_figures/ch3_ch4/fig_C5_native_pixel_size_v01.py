"""Fig C5: native pixel-size distribution of the 5,911 evaluation rows (0.5 m bins); rows in cubes with native pixel
≥ 10 m (native_coarser_than_target at 10 m) shaded."""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figdata_v01 as D  # noqa: E402
from common import figstyle_v01 as S  # noqa: E402

FIG_ID = "fig_C5_native_pixel_size_v01"


def main():
    S.apply_style()
    p = D.read_csv(D.CH4 / "predictions_rows.csv", usecols=["row_id", "scid", "resolution", "representation",
                                                              "native_res_m", "status"])
    nat = p[(p.resolution == "native") & (p.representation == D.RAW)].drop_duplicates("row_id")
    assert len(nat) == 5911, len(nat)
    ten = p[(p.resolution == "10m") & (p.representation == D.RAW)]
    nc = ten[ten.status == "native_coarser_than_target"]
    summ = D.read_csv(D.CH4 / "native_pixel_size_summary.csv")
    s_all = summ[summ.scope == "all evaluation rows"].iloc[0]
    assert abs(nat.native_res_m.median() - s_all["50%"]) < 1e-9 and abs(nat.native_res_m.max() - s_all["max"]) < 1e-9
    ge10 = nat[nat.native_res_m >= 10]
    assert set(ge10.row_id) == set(nc.row_id), "rows >= 10 m != native_coarser_than_target rows"
    n_cubes_ge10 = ge10.scid.nunique()

    bins = np.arange(1.5, 12.01, 0.5)
    fig, ax = plt.subplots(figsize=(S.SINGLE, 5.2 * S.CM))
    lo = nat[nat.native_res_m < 10].native_res_m
    hi = ge10.native_res_m
    ax.hist([lo, hi], bins=bins, stacked=True, color=["#8C8C8C", S.INK], lw=0.3, ec="white",
            label=["< 10 m", "≥ 10 m"])
    hmax = np.histogram(hi, bins=bins)[0].max()
    ax.text(11.5, hmax + 80, f"{len(hi)} rows\n{n_cubes_ge10} cubes", ha="center", va="bottom", fontsize=6.2,
            color=S.INK)
    ax.axvline(10, color=S.INK, lw=0.7, ls="--")
    ax.text(10.1, ax.get_ylim()[1] * 0.97, "10 m target", fontsize=6.2, color=S.INK, ha="left", va="top",
            rotation=90)
    med = nat.native_res_m.median()
    ax.axvline(med, color=S.INK_2, lw=0.7, ls=":")
    ax.text(med + 0.1, ax.get_ylim()[1] * 0.97, f"median {med:.1f} m", fontsize=6.2, color=S.INK_2, ha="left",
            va="top")
    ax.set_xlabel("Native pixel size (m)")
    ax.set_ylabel("Evaluation rows")
    ax.set_xlim(1.5, 12)
    ax.legend(loc="upper left", fontsize=6.2, bbox_to_anchor=(0.4, 0.8), handlelength=1.2)
    ax.grid(axis="y")
    ax.set_axisbelow(True)

    counts, _ = np.histogram(nat.native_res_m, bins=bins)
    c_hi, _ = np.histogram(hi, bins=bins)
    out = pd.DataFrame({"bin_lo_m": bins[:-1], "bin_hi_m": bins[1:], "n_rows": counts, "n_rows_ge10": c_hi})
    cap = (f"Native pixel size of the {len(nat):,} evaluation rows (reference pixels with status ok; one row per "
           f"point × image cube), in 0.5 m bins. AVIRIS-NG pixel size varies with flight altitude: median "
           f"{med:.1f} m, range {nat.native_res_m.min():.1f}–{nat.native_res_m.max():.1f} m. Black: {len(hi)} rows "
           f"in {n_cubes_ge10} cubes whose native pixel is ≥ 10 m; at the 10 m target these rows keep their native "
           f"pixel (status native_coarser_than_target) and are dropped in the Chapter 4 variant "
           f"excl_native_coarser (which drops 559 rows in total relative to all 5,911, including the 28 rows invalid "
           f"at some resolution). Of the 17 usable cubes with native pixel ≥ 10 m (Phase 3 map run), {n_cubes_ge10} "
           f"contain evaluation rows. Source: Phase 3 points run points_full_20261119_025531 (predictions_rows.csv, "
           f"native_res_m; checked against native_pixel_size_summary.csv).")
    p_ = S.save_fig(fig, D.FIG_ROOT / "ch4", FIG_ID, out, cap,
                    [D.CH4 / "predictions_rows.csv", D.CH4 / "native_pixel_size_summary.csv"], __file__)
    print(p_, len(hi), n_cubes_ge10)


if __name__ == "__main__":
    main()
