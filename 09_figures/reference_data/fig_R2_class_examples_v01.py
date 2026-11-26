"""Fig R2 (C17) series: per-class example points (typical / difficult) on the 0.5 m NGI RGB aerial photo with the
AVIRIS-NG native pixel grid and the containing 10 / 30 / 60 m cells (resample_v01 grid). One figure per class:
fig_R2_examples_<class>_v01. Points chosen by the user on 2026-11-22 from phase6_c17_candidates_v01_20261122_155748.

Gates: native map raster transform == Phase 3 fine grid; drawn cell (row, col) == Phase 3 coarse_row / coarse_col
for the row (Raw, own fold). Aerial photo warped (bilinear) to the cube CRS for display only; 1-99 % stretch.
"""
import sys
from pathlib import Path

import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fig6data_v01 as D  # noqa: E402
from common import figstyle_v01 as S  # noqa: E402
from common.preprocessing import reproject_points  # noqa: E402

# (class id, slot, row_id, TARGET_FID, why)
CHOICES = [
    (0, "Typical", 3548, 1884, "all 9 models correct; homogeneous stand"),
    (0, "Difficult", 1015, 522, "moved point (VHR review: sparse, edge case); 0/9 models correct"),
    (1, "Typical", 2473, 1103, "all 9 models correct; homogeneous stand"),
    (1, "Difficult", 2460, 1090, "homogeneous stand predicted Pinus by all 9 models"),
    (2, "Typical", 2326, 1003, "all 9 models correct; homogeneous stand"),
    (2, "Difficult", 1229, 665, "sparse Acacia (VHR note); 0/9 models correct"),
    (3, "Typical", 5235, 2609, "all 9 models correct; homogeneous stand"),
    (3, "Difficult", 592, 272, "predicted Fynbos by all 9 models"),
    (4, "Typical", 4307, 2119, "all 9 models correct; homogeneous stand"),
    (4, "Difficult", 93, 40, "0/9 models correct; mixed 30 m cell"),
    (5, "Typical", 5754, 2914, "all 9 models correct; homogeneous stand"),
    (5, "Difficult", 5646, 2848, "most heterogeneous candidate (native 3x3 SAM 0.099 rad); 0/9 correct"),
]
HALF = 75.0
RES = [(None, "native"), (10.0, "10m"), (30.0, "30m"), (60.0, "60m")]
HALO = [pe.Stroke(linewidth=2.6, foreground="black"), pe.Normal()]


def main():
    S.apply_style()
    pred = D.read_csv(D.CH4 / "predictions_rows.csv",
                      usecols=["row_id", "TARGET_FID", "scid", "fold", "resolution", "representation", "predicted",
                               "true", "status", "coarse_row", "coarse_col", "native_res_m"])
    pred = pred[pred.row_id.isin([c[2] for c in CHOICES])]
    c18 = D.read_csv(D.C18 / "c18_scores_v01.csv")
    pts = D.points().set_index("TARGET_FID")
    for cls in range(6):
        rows = [c for c in CHOICES if c[0] == cls]
        fig, axs = plt.subplots(2, 4, figsize=(S.FULL, 8.7 * S.CM))
        data, years_all, gaps = [], set(), []
        for i, (_, slot, row_id, fid, why) in enumerate(rows):
            pr = pred[pred.row_id == row_id]
            assert pr.TARGET_FID.iloc[0] == fid and int(pr["true"].iloc[0]) == cls
            scid = pr.scid.iloc[0]
            fold = int(pr.fold.iloc[0])
            g, crs = D.check_grid(scid)
            x, y = reproject_points([pts.loc[fid, "x"]], [pts.loc[fid, "y"]], "EPSG:32734", crs.to_wkt())
            x, y = float(x[0]), float(y[0])
            bounds = (x - HALF, y - HALF, x + HALF, y + HALF)
            rgb, ext, years, tiles, cov, filled = D.aerial_rgb(bounds, crs)
            assert cov > 0.99, (fid, cov)
            years_all |= years
            img = D.stretch(rgb, filled)
            for j, (t, lab) in enumerate(RES):
                ax = axs[i, j]
                ax.imshow(img, extent=ext, interpolation="nearest")
                ax.set_xlim(bounds[0], bounds[2])
                ax.set_ylim(bounds[1], bounds[3])
                ax.set_xticks([])
                ax.set_yticks([])
                for s in ax.spines.values():
                    s.set_visible(True)
                    s.set_color(S.INK_3)
                    s.set_linewidth(0.5)
                # native grid
                a_nat, lw_nat = (0.9, 0.4) if t is None else (0.35, 0.3)
                xs = g["x0"] + g["dx"] * np.arange(np.ceil((bounds[0] - g["x0"]) / g["dx"]),
                                                   np.floor((bounds[2] - g["x0"]) / g["dx"]) + 1)
                ys = g["y0"] - g["dy"] * np.arange(np.ceil((g["y0"] - bounds[3]) / g["dy"]),
                                                   np.floor((g["y0"] - bounds[1]) / g["dy"]) + 1)
                for v in xs:
                    ax.axvline(v, color="white", lw=lw_nat, alpha=a_nat, zorder=3)
                for v in ys:
                    ax.axhline(v, color="white", lw=lw_nat, alpha=a_nat, zorder=3)
                r_, c_, xl, yt, (cw, ch) = D.cell_of(g, t, x, y)
                if t is not None:
                    q = pr[(pr.resolution == lab) & (pr.representation == "Raw (~5.0nm)")].iloc[0]
                    assert (int(q.coarse_row), int(q.coarse_col)) == (r_, c_), (fid, lab, q.coarse_row, r_)
                    gx = g["x0"] + t * np.arange(np.ceil((bounds[0] - g["x0"]) / t), np.floor((bounds[2] - g["x0"]) / t) + 1)
                    gy = g["y0"] - t * np.arange(np.ceil((g["y0"] - bounds[3]) / t), np.floor((g["y0"] - bounds[1]) / t) + 1)
                    for v in gx:
                        ax.axvline(v, color="white", lw=0.6, alpha=0.9, zorder=4)
                    for v in gy:
                        ax.axhline(v, color="white", lw=0.6, alpha=0.9, zorder=4)
                ax.add_patch(Rectangle((xl, yt - ch), cw, ch, fill=False, ec="#F0E442",
                                       lw=1.0 if t is None else 1.3, zorder=9, path_effects=HALO))
                D.class_marker(ax, x, y, cls, size=13, edge="black", zorder=11, lw=0.5)
                pp_ = pr[pr.resolution == lab].set_index("representation")
                txt = []
                for rep, short in (("Raw (~5.0nm)", "Raw"), ("LDA", "LDA")):
                    v = pp_.loc[rep]
                    if v.status == "coarse_invalid" or pd.isna(v.predicted):
                        txt.append(f"{short} –")
                    else:
                        txt.append(f"{short} {S.CLASS_SHORT[int(v.predicted)]}")
                ax.text(0.03, 0.97, " · ".join(txt), transform=ax.transAxes, ha="left", va="top", fontsize=6,
                        color=S.INK, bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85), zorder=10)
                sc = c18[(c18.row_id == row_id) & (c18.scale == ("native3x3" if t is None else lab))].iloc[0]
                if i == 0:
                    ax.set_title("native pixel grid" if t is None else f"{int(t)} m cell", fontsize=7.5, pad=3)
                if j == 0:
                    D.scale_bar(ax, 50, loc=(0.06, 0.06))
                    D.north_arrow(ax, loc=(0.9, 0.72), size=0.16)
                data.append({"class": S.CLASS_NAMES[cls], "slot": slot, "TARGET_FID": fid, "row_id": row_id,
                             "fold": fold, "scid": scid, "cube_crs": crs.to_string(), "native_px_m": round(g["dx"], 3),
                             "resolution": lab, "cell_row": r_, "cell_col": c_, "cell_left": xl, "cell_top": yt,
                             "cell_w_m": cw, "cell_h_m": ch, "point_x_cube": x, "point_y_cube": y,
                             "raw_pred": txt[0], "lda_pred": txt[1],
                             "sam_rad": sc.sam_rad, "bright_cv": sc.bright_cv, "valid_fraction": sc.valid_fraction,
                             "aerial_years": ";".join(sorted(years)), "aerial_tiles": ";".join(tiles),
                             "why": why})
            yrs = ",".join(sorted(years))
            gaps.append(f"{slot.lower()} {yrs} ({FLIGHT_GAP(years)})")
            fit = "holdout" if fold == 0 else f"CV fold {fold}"
            axs[i, 0].set_ylabel(f"{slot}\nID {fid} · {fit}\n{g['dx']:.1f} m pixels · photo {yrs}", fontsize=6.5,
                                 labelpad=3)
        fig.tight_layout(h_pad=0.4, w_pad=0.3, rect=(0, 0, 1, 0.955))
        fig.text(0.01, 0.995, S.CLASS_NAMES[cls], fontsize=8.5, ha="left", va="top", fontweight="bold")
        fig_id = f"fig_R2_examples_{S.CLASS_SHORT[cls]}_v01"
        d = pd.DataFrame(data)
        typ, dif = rows[0], rows[1]
        cap = (
            f"{S.CLASS_NAMES[cls]} reference points: a typical example (top; ID {typ[3]}: {typ[4]}) and a difficult "
            f"example (bottom; ID {dif[3]}: {dif[4]}). Background: NGI rectified aerial photograph, local 0.5 m RGB "
            f"tile (photo year: {'; '.join(gaps)}; AVIRIS-NG flights {D.FLIGHT_YEAR}), warped bilinearly to the "
            f"image cube's CRS for display only, linear 1–99 % stretch. (The VHR review of the sample points used "
            f"0.25 m imagery viewed online; the figures use the local 0.5 m tiles.) Thin white lines: AVIRIS-NG native "
            f"pixel grid of the cube the point was evaluated on; thicker white lines: the 10 / 30 / 60 m aggregation "
            f"grid (area-weighted, anchored at the cube's outer top-left corner; common/resample_v01.py); yellow box: "
            f"the pixel or cell containing the point. Marker: point location (shapefile geometry). Labels: predicted "
            f"class of the Raw and LDA models at that resolution, each evaluated with the model of the point's own fold "
            f"(holdout points: final model; CV points: the fold model that did not see them); P Pinus, E Eucalyptus, "
            f"A Acacia, IF Indigenous Forest, FB Fynbos, RV Renosterveld. Window 150 m × 150 m, north up (grid north "
            f"of the cube CRS, {d.cube_crs.iloc[0]}); scale bar 50 m. Examples were chosen only where the aerial "
            f"photographs cover the point: the local tiles cover clusters around Stellenbosch, Hessequa (Swellendam "
            f"group) and Knysna–Tsitsikamma only (34 % of the AVIRIS-NG footprint). Typical = correct by all 9 models "
            f"at native resolution and by Raw, LDA, AB FE all and PCA at 10 / 30 / 60 m, lowest native 3×3 spectral "
            f"angle; difficult = misclassified or flagged in the VHR review. Sources: Phase 3 points run "
            f"points_full_20261119_025531; C18 run c18_heterogeneity_v01_20261122_154946; map_full rasters (grid); "
            f"NGI tiles {', '.join(sorted(set(sum([t.split(';') for t in d.aerial_tiles], []))))}.")
        p = S.save_fig(fig, D.FIG_ROOT / "ch3", fig_id, d, cap,
                       [D.CH4 / "predictions_rows.csv", D.C18 / "c18_scores_v01.csv", D.QUICK / "points_v01.csv",
                        D.QUICK / "aerial_tiles_v01.gpkg", D.MAPS], __file__)
        print(p)


def FLIGHT_GAP(years):
    g = sorted(D.FLIGHT_YEAR - int(y) for y in years)
    return f"{g[0]} years before the flights" if len(set(g)) == 1 else f"{g[0]}–{g[-1]} years before the flights"


if __name__ == "__main__":
    main()
