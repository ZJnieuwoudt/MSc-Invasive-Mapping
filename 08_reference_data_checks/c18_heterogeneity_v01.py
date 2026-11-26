"""Phase 6 C18 (v01): spectral heterogeneity of each evaluation row's native 3x3 neighbourhood and its
10 / 20 / 30 / 60 m cells. Env: base_geo (h5py). NO predictions are read here (D6: thresholds are fixed first).

Usage
  python c18_heterogeneity_v01.py --cubes-dir <dir> --out <run_dir> [--limit-cubes N]   (resumable: per-cube CSVs)
  python c18_heterogeneity_v01.py --out <run_dir> --finalize                            (combine + thresholds)

Rows: training_table_v05 rows with status == ok; point = shapefile geometry keyed by row_id (as classify_hypercube
v_1_1_1). Pre-processing only through common.preprocessing (v03); cell geometry only through common.resample_v01
(CoarseGrid row/col index + overlap weights; Phase 3 grid anchored at the cube's outer top-left corner).

Scores (user decisions D5, 2026-11-22), over the VALID (status ok) native pixels of the neighbourhood, each pixel
weighted by its overlap area with the cell (resample_v01 axis weights; native 3x3 = weight 1 each):
  sam_rad   (MAIN, "mixed cover"): weighted mean spectral angle (rad) of each pixel to the weighted cell mean.
  bright_cv ("brightness heterogeneity", shadow / gaps): weighted CV (population SD / mean) of the per-pixel mean
            reflectance over the 369 canonical bands.
  bandcv    (sensitivity, CSV only): mean over bands of the weighted per-band CV.
Circular secondary (labelled circular): share_raw / share_lda = area-weighted share of the cell's classified native
pixels that the FINAL Raw / LDA native maps (map_full) assign to the row's true class.
Gates: (1) the weighted mean / valid fraction computed from the weights equals rs.aggregate (max |diff| <= 1e-12);
(2) the native pixel equals the table's pixel_row / pixel_col.
Cells: identity grids (native pixel >= target) have one pixel -> scores NaN, flag identity=1.
Thresholds (--finalize): per score, the 90th percentile of the native 3x3 scores over all ok rows with a finite score
(D6), written to c18_thresholds_v01.json before any join with predictions (that join is a separate script).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from common import preprocessing as pp  # noqa: E402
from common import resample_v01 as rs  # noqa: E402
from common import config as C  # noqa: E402

TABLE = C.path("tables_dir") / "training_table_v05_20261118.csv"
SHP = C.path("sample_points_vhr")
MAPS = C.path("outputs_dir") / C.run("map_full") / "cubes"
TARGETS = (10.0, 20.0, 30.0, 60.0)
MAP_MODELS = {"raw": "Raw_5.0nm", "lda": "LDA"}
H5_CACHE_BYTES = 2 * 1024 ** 3
PCTL = 90.0
SCORES = ("sam_rad", "bright_cv", "bandcv")


def load_rows():
    hdr = pd.read_csv(TABLE, nrows=0).columns
    keep = ["row_id", "TARGET_FID", "scid", "class_id", "status", "pixel_row", "pixel_col", "easting", "northing"]
    t = pd.read_csv(TABLE, usecols=[c for c in keep if c in hdr], low_memory=False)
    import geopandas as gpd
    shp = gpd.read_file(SHP)
    assert shp.crs.to_epsg() == 32734
    rec = pd.DataFrame({"row_id": np.arange(len(shp)), "fid_shp": shp.TARGET_FID.values,
                        "x": shp.geometry.x.values, "y": shp.geometry.y.values})
    t = t.merge(rec, on="row_id", how="left")
    ex = t.x.isna()
    if ex.any():
        by = rec.groupby("fid_shp")[["x", "y"]].first()
        t.loc[ex, "x"] = t.loc[ex, "TARGET_FID"].map(by.x).values
        t.loc[ex, "y"] = t.loc[ex, "TARGET_FID"].map(by.y).values
    assert (t.loc[~ex, "fid_shp"] == t.loc[~ex, "TARGET_FID"]).all()
    return t[t.status == "ok"].copy()


def weights_for_cell(gr, I, J, r0, c0, shape):
    W = np.zeros(shape, dtype=np.float64)
    for ri, wr in zip(gr.row_idx[I], gr.row_w[I]):
        if wr <= 0:
            continue
        for ci, wc in zip(gr.col_idx[J], gr.col_w[J]):
            if wc > 0:
                W[ri - r0, ci - c0] += wr * wc
    return W


def scores(X, W):
    """X (n, B) valid pixels, W (n,) weights > 0. Returns dict of scores + weighted mean."""
    sw = W.sum()
    m = (W[:, None] * X).sum(0) / sw
    nx = np.linalg.norm(X, axis=1)
    cosang = np.clip((X @ m) / (nx * np.linalg.norm(m)), -1.0, 1.0)
    sam = float((W * np.arccos(cosang)).sum() / sw)
    b = X.mean(1)
    bb = (W * b).sum() / sw
    bcv = float(np.sqrt((W * (b - bb) ** 2).sum() / sw) / bb)
    sd = np.sqrt((W[:, None] * (X - m) ** 2).sum(0) / sw)
    with np.errstate(divide="ignore", invalid="ignore"):
        bandcv = float(np.nanmean(sd / np.abs(m)))
    return {"sam_rad": sam, "bright_cv": bcv, "bandcv": bandcv}, m


def map_paths(scid):
    d = MAPS / scid / "maps" / scid
    return {k: d / v / f"{scid}_{v}_native_classified.tif" for k, v in MAP_MODELS.items()}


def do_cube(cube, rows, canonical):
    import h5py
    import rasterio
    from rasterio.windows import Window
    g = pp.cube_grid(cube)
    fine = rs.fine_grid(g["easting"], g["northing"])
    grids = {t: rs.CoarseGrid(fine, t) for t in TARGETS}
    xs, ys = pp.reproject_points(rows.x.values, rows.y.values, pp.SAMPLE_CRS, g["crs_wkt"])
    pr, pc, inside = pp.point_to_pixel(xs, ys, g["easting"], g["northing"])
    cells = {t: gr.cell_of(xs, ys) for t, gr in grids.items()}
    scid = rows.scid.iloc[0]
    mp = map_paths(scid)
    mds = {k: rasterio.open(p) for k, p in mp.items() if p.exists()}
    for ds_ in mds.values():
        assert (ds_.height, ds_.width) == (fine["ny"], fine["nx"]), (scid, ds_.shape)
    out, gate = [], {"max_mean_diff": 0.0, "max_frac_diff": 0.0, "pixel_mismatch": 0}
    order = sorted(range(len(rows)), key=lambda i: (pr[i] // 256, pc[i] // 256, pr[i], pc[i]))
    with h5py.File(cube, "r", rdcc_nbytes=H5_CACHE_BYTES, rdcc_nslots=1_000_003, rdcc_w0=1.0) as f:
        ds = f["reflectance/reflectance"]
        for i in order:
            r = rows.iloc[i]
            if not inside[i]:
                out.append({"row_id": r.row_id, "scale": "native3x3", "note": "outside"})
                continue
            if (pr[i], pc[i]) != (int(r.pixel_row), int(r.pixel_col)):
                gate["pixel_mismatch"] += 1
            r0, r1 = max(pr[i] - 1, 0), min(pr[i] + 2, fine["ny"])
            c0, c1 = max(pc[i] - 1, 0), min(pc[i] + 2, fine["nx"])
            for t, gr in grids.items():
                I, J, ins = cells[t][0][i], cells[t][1][i], cells[t][2][i]
                if ins:
                    a, b = gr.fine_rows([I])
                    c, d = gr.fine_cols([J])
                    r0, r1, c0, c1 = min(r0, a), max(r1, b), min(c0, c), max(c1, d)
            raw = ds[:, r0:r1, c0:c1]
            Xw, sw_, _ = pp.preprocess_spectra(pp.cube_to_rows(raw), g["wavelengths"], canonical)
            h, w = r1 - r0, c1 - c0
            Xw = Xw.reshape(h, w, -1)
            valid = (sw_ == pp.STATUS_OK).reshape(h, w)
            cls = {k: m.read(1, window=Window(c0, r0, w, h)) for k, m in mds.items()}
            # native 3x3
            W3 = np.zeros((h, w))
            W3[max(pr[i] - 1, 0) - r0:min(pr[i] + 2, fine["ny"]) - r0,
               max(pc[i] - 1, 0) - c0:min(pc[i] + 2, fine["nx"]) - c0] = 1.0
            todo = [("native3x3", W3, False, 1.0, np.nan)]
            for t, gr in grids.items():
                I, J, ins = cells[t][0][i], cells[t][1][i], cells[t][2][i]
                if not ins:
                    out.append({"row_id": r.row_id, "scale": f"{int(t)}m", "note": "cell_outside_grid"})
                    continue
                todo.append((f"{int(t)}m", weights_for_cell(gr, I, J, r0, c0, (h, w)), gr.identity, gr.area_norm,
                             (gr, I, J)))
            for scale, W, ident, norm, ref in todo:
                Wv = W * valid
                sel = Wv > 0
                rec = {"row_id": int(r.row_id), "scid": scid, "scale": scale, "identity": int(bool(ident)),
                       "native_px_m": round(fine["dx"], 3), "n_px_overlap": int((W > 0).sum()),
                       "n_px_valid": int(sel.sum()), "valid_fraction": float(Wv.sum() / (W.sum() if scale == "native3x3" else norm))}
                if ref is not None and not (isinstance(ref, float)):
                    gr, I, J = ref
                    mean_rs, frac_rs = rs.aggregate(Xw, valid, gr, [I], [J], r0, c0)
                    gate["max_frac_diff"] = max(gate["max_frac_diff"], abs(frac_rs[0, 0] - rec["valid_fraction"]))
                    rec["cell_row"], rec["cell_col"] = int(I), int(J)
                if sel.sum() >= 2 and not ident:
                    sc, m = scores(Xw[sel], Wv[sel])
                    rec.update(sc)
                    if ref is not None and not isinstance(ref, float):
                        gate["max_mean_diff"] = max(gate["max_mean_diff"], float(np.nanmax(np.abs(mean_rs[0, 0] - m))))
                for k, c in cls.items():
                    good = sel & (c <= 5)
                    den = Wv[good].sum()
                    rec[f"share_{k}"] = float(Wv[good & (c == int(r.class_id))].sum() / den) if den > 0 else np.nan
                out.append(rec)
    for m in mds.values():
        m.close()
    return pd.DataFrame(out), gate, {k: str(v) for k, v in mp.items() if not v.exists()}


def run(args):
    out = Path(args.out)
    (out / "cubes").mkdir(parents=True, exist_ok=True)
    rows = load_rows()
    canonical = pp.load_canonical_wavelengths()
    cubes = {p.name.split("_L2A")[0]: p for p in Path(args.cubes_dir).glob("*.nc")
             if not any(e in p.name for e in pp.EXCLUDED_CUBES)}
    todo = [s for s in sorted(cubes) if s in set(rows.scid)]
    if args.limit_cubes:
        todo = todo[:args.limit_cubes]
    log = open(out / "c18_log_v01.txt", "a", encoding="utf-8")
    t_all = time.time()
    for k, scid in enumerate(todo):
        dst = out / "cubes" / f"{scid}.csv"
        if dst.exists():
            continue
        t0 = time.time()
        rr = rows[rows.scid == scid].reset_index(drop=True)
        df, gate, missing = do_cube(cubes[scid], rr, canonical)
        tmp = dst.with_suffix(".tmp")
        df.to_csv(tmp, index=False)
        tmp.replace(dst)
        msg = (f"{k + 1}/{len(todo)} {scid}: {len(rr)} rows in {time.time() - t0:.1f} s; gate {gate}"
               + (f"; MISSING maps {missing}" if missing else ""))
        print(msg, flush=True)
        log.write(msg + "\n")
        log.flush()
        if gate["max_mean_diff"] > 1e-12 or gate["max_frac_diff"] > 1e-12 or gate["pixel_mismatch"]:
            raise SystemExit(f"GATE FAILED for {scid}: {gate}")
    msg = f"done {len(todo)} cubes in {time.time() - t_all:.1f} s"
    print(msg)
    log.write(msg + "\n")


def finalize(args):
    out = Path(args.out)
    parts = sorted((out / "cubes").glob("*.csv"))
    d = pd.concat([pd.read_csv(p, float_precision="round_trip") for p in parts], ignore_index=True)
    d.to_csv(out / "c18_scores_v01.csv", index=False)
    nat = d[d.scale == "native3x3"]
    thr = {"rule": f"{PCTL:g}th percentile of the native 3x3 score over all ok rows with a finite score (D6)",
           "written_before_any_prediction_join": True, "n_cubes": len(parts), "n_rows": int(nat.row_id.nunique())}
    for s in SCORES:
        v = nat[s].dropna().to_numpy()
        thr[s] = {"threshold": float(np.percentile(v, PCTL)), "n": int(len(v))}
    (out / "c18_thresholds_v01.json").write_text(json.dumps(thr, indent=1))
    print(json.dumps(thr, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cubes-dir", default=str(C.path("cubes_dir")))
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit-cubes", type=int, default=0)
    ap.add_argument("--finalize", action="store_true")
    a = ap.parse_args()
    finalize(a) if a.finalize else run(a)
