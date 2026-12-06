"""Fig M1 (C19) series: classified-map excerpts (map_full, final-fit models) next to the 0.5 m NGI aerial photo, for
AB FE all (highest native BA in Phase 4, D8) and PCA at native / 10 / 30 / 60 m. Areas chosen by the user on
2026-11-22 from phase6_c19_proposals_v01_20261122_171223: X1, X3, X4, X5, X6 (1.5 km x 1.5 km, one cube each, D9).
Two versions per area: _masked (main; inclusion mask shown, display only) and _unmasked.

v02 (2026-12-06): excerpt IDs renumbered to match the thesis text, without a gap: proposal X1->X1, X3->X2, X4->X3,
X5->X4, X6->X5 (titles, captions, file names and the data CSV; column proposal_area keeps the proposal ID).
Rendering otherwise as v01. Output goes to a NEW run folder <outputs_dir>/fig_M1_excerpts_v02_<timestamp>/.

Pixel categories: classes 0-5 (palette), 6 Unclassified (#BBBBBB), 255 NoData inside the AVIRIS-NG footprint union =
outside this flight line (white, grey hatch), outside the footprint union = no AVIRIS-NG coverage (dark grey);
masked version: pixels whose inclusion-mask value (nearest 10 m mask pixel at the pixel / cell centre) is 0 are
drawn at 25 % opacity over light grey ("outside inclusion mask"). The mask never changes a class or a statistic.
Points (D10): holdout rows of this cube, own fold (= final model, identical to the map at holdout rows; Phase 3
check 45/45): correct = class marker, misclassified = X in the true-class colour; coarse_invalid = hollow grey;
training rows (CV folds) = small dark dots.
"""
import sys
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from rasterio.features import geometry_mask
from rasterio.windows import Window, from_bounds

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fig6data_v01 as D  # noqa: E402
from common import figstyle_v01 as S  # noqa: E402
from common.preprocessing import reproject_points  # noqa: E402

PROPOSALS = D.OUT_ROOT / D.C.run("c19_proposals") / "c19_proposals_v01.csv"
AREAS = ["X1", "X3", "X4", "X5", "X6"]                 # proposal IDs (rows of the proposals table)
THESIS_ID = {"X1": "X1", "X3": "X2", "X4": "X3", "X5": "X4", "X6": "X5"}   # v02: IDs used in the thesis
WIN = 1500.0
MODELS = ["AB FE all", "PCA"]
RES = ["native", "10m", "30m", "60m"]
NOCOV = "#6E6E6E"
OUTMASK_GREY = "#E6E6E6"
NODATA_HATCH = "#9A9A9A"


def palette():
    p = np.ones((256, 3))
    for k in S.CLASS_IDS:
        p[k] = to_rgb(S.CLASS_COLORS[k])
    p[6] = to_rgb(S.UNCLASSIFIED_COLOR)
    return p


def read_window(path, bounds):
    with rasterio.open(path) as s:
        w = from_bounds(*bounds, transform=s.transform)
        c0, r0 = int(np.floor(w.col_off)), int(np.floor(w.row_off))
        w = Window(c0, r0, int(np.ceil(w.width)) + 2, int(np.ceil(w.height)) + 2)
        a = s.read(1, window=w, boundless=True, fill_value=255)
        tr = s.window_transform(w)
        return a, tr, s.crs


def centres(tr, shape):
    r, c = np.mgrid[0:shape[0], 0:shape[1]]
    x = tr.c + (c + 0.5) * tr.a
    y = tr.f + (r + 0.5) * tr.e
    return x, y


def mask_values(x, y, crs):
    with rasterio.open(D.MASK) as m:
        xs, ys = reproject_points(x.ravel(), y.ravel(), crs.to_wkt(), m.crs.to_wkt())
        col, row = ~m.transform * (np.asarray(xs), np.asarray(ys))
        col, row = np.floor(col).astype(int), np.floor(row).astype(int)
        r0, r1, c0, c1 = row.min(), row.max() + 1, col.min(), col.max() + 1
        a = m.read(1, window=Window(c0, r0, c1 - c0, r1 - r0), boundless=True, fill_value=0)
        return a[row - r0, col - c0].reshape(x.shape)


def render(area, r, masked, pts_pred, train, aviris, pal):
    crs = rasterio.crs.CRS.from_string(r.crs)
    b = (r.cx - WIN / 2, r.cy - WIN / 2, r.cx + WIN / 2, r.cy + WIN / 2)
    rgb, ext, years, tiles, covf, filled = D.aerial_rgb(b, crs, res=1.0)
    assert covf > 0.99, (area, covf)
    W = S.FULL
    fig = plt.figure(figsize=(W, 7.4 * S.CM))
    gs = fig.add_gridspec(2, 6, width_ratios=[1, 1, 1, 1, 1, 1], height_ratios=[1, 1], wspace=0.05,
                          hspace=0.05, left=0.005, right=0.995, top=0.94, bottom=0.235)
    axa = fig.add_subplot(gs[:, 0:2])
    axa.imshow(D.stretch(rgb, filled), extent=ext, interpolation="bilinear")
    date = f"{r.scid[3:7]}-{r.scid[7:9]}-{r.scid[9:11]}"
    yrs = ",".join(sorted(years))
    axa.set_title(f"{area}  aerial photo {yrs} (0.5 m RGB)", fontsize=7, loc="left", pad=2)
    data, counts = [], []
    for i, m in enumerate(MODELS):
        for j, res in enumerate(RES):
            ax = fig.add_subplot(gs[i, 2 + j])
            a, tr, mcrs = read_window(D.map_path(r.scid, m, res), b)
            assert mcrs == crs
            img = pal[a].copy()
            x, y = centres(tr, a.shape)
            inside_av = geometry_mask([aviris.__geo_interface__], out_shape=a.shape, transform=tr, invert=True)
            nodata = (a == 255) & inside_av
            nocov = (a == 255) & ~inside_av
            img[nocov] = to_rgb(NOCOV)
            valid = a != 255
            mv = mask_values(x, y, crs)
            out = valid & (mv == 0)
            if masked:
                img[out] = 0.25 * img[out] + 0.75 * np.array(to_rgb(OUTMASK_GREY))
            ex = (tr.c, tr.c + tr.a * a.shape[1], tr.f + tr.e * a.shape[0], tr.f)
            ax.imshow(img, extent=ex, interpolation="nearest")
            if nodata.any():
                ax.contourf(np.linspace(ex[0], ex[1], a.shape[1]), np.linspace(ex[3], ex[2], a.shape[0]),
                            nodata.astype(float), levels=[0.5, 1.5], colors="none", hatches=["//////"])
            for coll in ax.collections:
                coll.set_edgecolor(NODATA_HATCH)
                coll.set_linewidth(0)
            # points
            q = pts_pred[(pts_pred.representation == m) & (pts_pred.resolution == res)]
            for _, p in q.iterrows():
                t = int(p["true"])
                if p.status == "coarse_invalid" or pd.isna(p.predicted):
                    ax.scatter(p.xc, p.yc, s=4, marker="o", facecolor="none", edgecolor=S.INK_3, lw=0.4, zorder=6)
                    state = "invalid cell"
                elif int(p.predicted) == t:
                    ax.scatter(p.xc, p.yc, s=4.5, marker=S.CLASS_MARKERS[t], facecolor=S.CLASS_COLORS[t],
                               edgecolor="black", lw=0.3, zorder=6)
                    state = "correct"
                else:
                    ax.scatter(p.xc, p.yc, s=8, marker="X", facecolor=S.CLASS_COLORS[t], edgecolor="black",
                               lw=0.3, zorder=7)
                    state = "wrong"
                data.append({"area": area, "model": m, "resolution": res, "TARGET_FID": p.TARGET_FID,
                             "row_id": p.row_id, "true": S.CLASS_SHORT[t],
                             "predicted": S.CLASS_SHORT.get(int(p.predicted), "-") if pd.notna(p.predicted) else "-",
                             "state": state, "x": p.xc, "y": p.yc})
            ax.scatter(train.xc, train.yc, s=0.5, color="#222222", zorder=5, linewidths=0)
            ax.set_xlim(b[0], b[2])
            ax.set_ylim(b[1], b[3])
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(True)
                sp.set_color(S.INK_3)
                sp.set_linewidth(0.4)
            if i == 0:
                ax.set_title("native" if res == "native" else res.replace("m", " m"), fontsize=7, pad=2)
            if j == 0:
                ax.text(0.03, 0.97, m, transform=ax.transAxes, ha="left", va="top", fontsize=6.3, color=S.INK,
                        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.9), zorder=12)
            nq = q[q.status != "coarse_invalid"]
            acc = (nq.predicted == nq["true"]).mean() if len(nq) else np.nan
            counts.append({"area": area, "model": m, "resolution": res, "n_pixels": int(a.size),
                           "pct_nodata_other_line": 100 * nodata.mean(), "pct_no_coverage": 100 * nocov.mean(),
                           "pct_unclassified": 100 * (a == 6).mean(),
                           "pct_outside_mask_of_valid": 100 * out.sum() / max(valid.sum(), 1),
                           "holdout_points": len(q), "holdout_correct_share": acc})
    for sp in axa.spines.values():
        sp.set_visible(True)
        sp.set_color(S.INK_3)
        sp.set_linewidth(0.4)
    axa.set_xlim(b[0], b[2])
    axa.set_ylim(b[1], b[3])
    axa.set_xticks([])
    axa.set_yticks([])
    D.scale_bar(axa, 500, loc=(0.06, 0.06))
    D.north_arrow(axa, loc=(0.92, 0.78), size=0.13)
    h = [Patch(fc=S.CLASS_COLORS[k], label=S.CLASS_NAMES[k]) for k in S.CLASS_IDS]
    h += [Patch(fc=S.UNCLASSIFIED_COLOR, label="Unclassified"),
          Patch(fc="white", ec=NODATA_HATCH, hatch="//////", lw=0.4, label="NoData (outside this flight line)"),
          Patch(fc=NOCOV, label="no AVIRIS-NG coverage")]
    if masked:
        h.append(Patch(fc=tuple(0.25 * np.array(to_rgb(S.CLASS_COLORS[4])) + 0.75 * np.array(to_rgb(OUTMASK_GREY))),
                       label="outside inclusion mask (faded)"))
    h += [Line2D([], [], ls="", marker="o", ms=4, mfc=S.INK_3, mec="black", mew=0.4,
                 label="holdout point, correct (class marker)"),
          Line2D([], [], ls="", marker="X", ms=5, mfc=S.INK_3, mec="black", mew=0.4,
                 label="holdout point, misclassified (true-class colour)"),
          Line2D([], [], ls="", marker="o", ms=1.5, color="#222222", label="training point")]
    fig.legend(handles=h, loc="lower center", ncol=5, fontsize=5.8, bbox_to_anchor=(0.5, 0.0), handlelength=1.3,
               columnspacing=0.8, handletextpad=0.3)
    return fig, pd.DataFrame(data), pd.DataFrame(counts), yrs, date, tiles


def main():
    S.apply_style()
    pk = D.read_csv(PROPOSALS).set_index("area")
    pr = D.read_csv(D.CH4 / "predictions_rows.csv", usecols=["row_id", "TARGET_FID", "scid", "fold", "resolution",
                                                              "representation", "true", "predicted", "status"])
    pts = D.points().set_index("TARGET_FID")
    dis = gpd.read_file(D.QL / "quicklooks_merged_disolved.shp")
    pal = palette()
    from datetime import datetime
    out_dir = D.OUT_ROOT / f"fig_M1_excerpts_v02_{datetime.now():%Y%m%d_%H%M%S}"
    out_dir.mkdir(parents=True, exist_ok=False)
    for area in AREAS:
        label = THESIS_ID[area]
        r = pk.loc[area]
        crs = rasterio.crs.CRS.from_string(r.crs)
        D.check_grid(r.scid)
        aviris = dis.to_crs(crs).geometry.union_all()
        d = pr[pr.scid == r.scid].copy()
        xs, ys = reproject_points(pts.loc[d.TARGET_FID, "x"].values, pts.loc[d.TARGET_FID, "y"].values,
                                  "EPSG:32734", crs.to_wkt())
        d["xc"], d["yc"] = xs, ys
        b = (r.cx - WIN / 2, r.cy - WIN / 2, r.cx + WIN / 2, r.cy + WIN / 2)
        d = d[(d.xc >= b[0]) & (d.xc < b[2]) & (d.yc >= b[1]) & (d.yc < b[3])]
        hold = d[(d.fold == 0) & d.representation.isin(MODELS)]
        train = d[(d.fold != 0)].drop_duplicates("row_id")
        assert hold.row_id.nunique() == r.n_holdout, (area, hold.row_id.nunique(), r.n_holdout)
        for masked in (True, False):
            fig, data, counts, yrs, date, tiles = render(label, r, masked, hold, train, aviris, pal)
            fig_id = f"fig_M1_excerpt_{label}_{'masked' if masked else 'unmasked'}_v02"
            gap = D.FLIGHT_YEAR - int(sorted(yrs.split(","))[0])
            nh = hold.row_id.nunique()
            c = counts.set_index(["model", "resolution"])
            acc = "; ".join(f"{m} {', '.join(f'{res} {100 * c.loc[(m, res), 'holdout_correct_share']:.0f} %' for res in RES)}"
                            for m in MODELS)
            cap = (
                f"Map excerpt {label} ({r.cluster}; {WIN / 1000:.1f} km × {WIN / 1000:.1f} km; image cube {r.scid}, "
                f"acquired {date}, native pixel {r.native_px_m:.1f} m). Left: NGI rectified aerial photograph "
                f"({yrs}; {gap} years before the AVIRIS-NG flights), local 0.5 m RGB tiles warped bilinearly to the "
                f"cube CRS and shown at 1 m for display, linear 1–99 % stretch. Right: classified maps of the final "
                f"AB FE all model (highest native balanced accuracy in Phase 4) and the final PCA model at native, 10, "
                f"30 and 60 m (area-weighted aggregation of the pre-processed spectra; Phase 3 map run map_full, "
                f"classify_hypercube_v_1_1_1). Class colours as in the QGIS style class_palette_v01.qml; Unclassified "
                f"grey; hatched white: NoData of this cube (outside this flight line, or pixels without a valid "
                f"spectrum); dark grey: no AVIRIS-NG coverage (dissolved quicklook footprints). "
                + ("Faded colours: outside the inclusion mask (display only: the mask removes, as far as possible, "
                   "land cover outside the six trained classes — anthropic land cover and low vegetation, Sentinel-2 "
                   "NDVI below 0.15 — with the Pinus, Eucalyptus and Acacia stands added back; nearest 10 m mask "
                   "pixel at each pixel or cell centre). The mask does not change any class or statistic. "
                   if masked else "No inclusion mask applied (see the _masked version). ")
                + f"Markers: the {nh} holdout points of this cube in the excerpt, scored with the final model "
                f"(the model that did not see them; map value = point prediction at holdout rows): class marker = "
                f"correct, X in the true-class colour = misclassified; small dots: {train.row_id.nunique()} training "
                f"points (seen by the final model; not scored). Holdout correct: {acc}. Excerpts were chosen only "
                f"where the aerial tiles cover the area (Stellenbosch, Hessequa and Knysna–Tsitsikamma clusters). "
                f"CRS {r.crs}; north up; scale bar 500 m.")
            out = pd.concat([data.assign(kind="point"), counts.assign(kind="panel")], ignore_index=True)
            out.insert(1, "proposal_area", area)
            p = S.save_fig(fig, out_dir, fig_id, out, cap,
                           [D.CH4 / "predictions_rows.csv", D.MAPS / r.scid, PROPOSALS, D.MASK,
                            D.QL / "quicklooks_merged_disolved.shp"] + [f"NGI tile {t}" for t in tiles], __file__)
            print(p, nh, len(train))


if __name__ == "__main__":
    main()
