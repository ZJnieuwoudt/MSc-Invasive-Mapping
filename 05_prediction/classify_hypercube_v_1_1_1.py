"""classify_hypercube v1.1.1 -- Chapter 4 prediction pipeline (Phase 3). v_1_1_0 + one parity-gate fix (kept: v_1_1_0, v_1_0_9).

v_1_1_1 (2026-11-19): table rows with status out_of_extent (row 962, v05 moved point 496) are checked to lie OUTSIDE
the cube grid instead of being compared spectrally (v_1_1_0 aborted on them in the first full points run). Nothing
else changed.

Applies the canonical control_16 model Pipelines (final fit + regenerated per-fold fits) to AVIRIS-NG cubes at
native resolution and at 10 / 20 / 30 / 60 m.

What changed vs v_1_0_9 (see Pipeline_continuity_tests/Phase3/PHASE3_REPORT.md):
  - ALL pre-processing through common/preprocessing.py (v03): float32 storage -> canonical 369 bands -> nodata ->
    pixel rules (neg_rule / high_rule) -> float64. No clipping, no own band selection / fallback, no artifact code.
    EXCLUDED_CUBES are skipped.
  - Masking at NATIVE resolution, before aggregation and before any model: only status-ok pixels are used.
    No vegetation mask (user decision 2026-11-19; v_1_0_9's mask excluded nothing anyway).
  - Coarse pixels: area-weighted mean over valid fine pixels on an exact target grid anchored at the cube's
    outer top-left corner (common/resample_v01.py). Valid if valid-area fraction >= MIN_VALID_FRACTION.
    Native >= target (11.2-11.6 m cubes at 10 m): the native pixel is used, status native_coarser_than_target.
  - Models: one sklearn Pipeline per (representation, fit) on the 369 canonical bands, md5-verified; one
    predict_proba per model and resolution (points mode).
  - Evaluation rows = split_metadata_v02 rows; each row is evaluated with its own fold's model (fold 0 -> final
    fit; fold k -> regenerated cvk fit) in its own cube, at its own pixel / containing coarse cell. The old
    'safe point' filter and the centre-based bounds check are gone.
  - Parity gate: every training-table row in a processed cube must give a native model input bit-identical to
    preprocess_spectra(table row); the run aborts otherwise.

Two environments (no single env can do both, CONFIRMED in Phase 3 planning):
  - driver (this file, default): BioScape_SK_202511 -- loads models, predicts, writes outputs
  - worker (`--worker job.json`): base_geo -- reads cubes (h5py), preprocesses, aggregates; started by the
    driver through BASE_GEO_PYTHON. The worker part imports only numpy / h5py / pyproj / common.*

Usage (BioScape_SK_202511):
    python classify_hypercube_v_1_1_0.py --mode points [--cube-folder DIR] [--tag NAME]
    python classify_hypercube_v_1_1_0.py --mode map --cubes ang20231022t092801_010 [...]
"""
import argparse
import hashlib
import json
import logging
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from common import preprocessing as pp      # noqa: E402
from common import resample_v01 as rs       # noqa: E402
from common import config as C  # noqa: E402

SCRIPT_VERSION = "v_1_1_1"

# ── Configuration ────────────────────────────────────────────────────────────────────────────────
MODEL_RUN_DIR = C.path("scoring_dir") / C.run("control16")
FOLD_PIPELINES_DIR = C.path("scoring_dir") / C.run("fold_pipelines")
EXPECTED_MODEL_COMMIT = "6a3bf3ad180c693ab287aea39ab82a20c70f27ef"
TABLE_PATH = C.path("tables_dir") / "training_table_v05_20261118.csv"
SPLIT_PATH = C.path("splits_dir") / "split_metadata_v02.json"
# Point coordinates come from the shapefile geometry at full precision (as build_training_table_v01/v05 did):
# the table's easting/northing columns are rounded to 0.001 m, which moves points that lie within ~1 mm of a pixel
# edge into the neighbouring pixel (found by the parity gate in the first smoke run: row_id 4399).
SHAPEFILE = C.path("sample_points_vhr")
COORD_TOLERANCE_M = 0.01                  # |shapefile geometry - table easting/northing| must be below this
CUBE_FOLDER = C.path("cubes_dir")
TEST_CUBE_FOLDER = C.path("test_cubes_dir")
OUTPUT_BASE = C.path("outputs_dir")
BASE_GEO_PYTHON = C.path("cube_io_python")   # cube-I/O environment (requirements-cube-io.txt)

RESOLUTIONS_M = [10, 20, 30, 60]          # coarse targets; 'native' is always included
MIN_VALID_FRACTION = 0.5                  # decided; a coarse cell is valid if valid area >= this fraction
SENSITIVITY_FRACTIONS = (0.25, 0.75)      # reported only (validity flips of evaluation rows); no reruns
REPRESENTATIONS = ["Raw (~5.0nm)", "PCA", "LDA", "ICA", "MNF", "AB FE all",
                   "SIM S2A-MSI (10)", "SIM S2A-MSI 10m (4)", "SIM EnMAP (215)"]
RF_CONFIG = "RF Standard"
EVAL_FOLDS = [0, 1, 2, 3, 4]              # 0 = holdout (final fit); 1-4 = CV folds (regenerated cvk fits)
MAP_FITS = ["final"]                      # map mode: final-fit models only
PREDICT_CHUNK = 500_000                   # map mode: rows per predict_proba call (memory bound only)
H5_CACHE_BYTES = 2 * 1024 ** 3            # points mode: h5py chunk cache (tiles are re-used across rows)

CLASS_IDS = [0, 1, 2, 3, 4, 5]
CLASS_NAMES = {0: "Pinus", 1: "Eucalyptus", 2: "Acacia", 3: "Indigenous Forest", 4: "Fynbos", 5: "Renosterveld"}
UNCLASSIFIED_VALUE = 6     # ground pixel / cell that could not be classified (rule-excluded or too little valid area)
NODATA_VALUE = 255         # no ground data at all (void pixel, or a cell without any non-void area)
RAT_CLASS_NAMES = {**CLASS_NAMES, UNCLASSIFIED_VALUE: "Unclassified", NODATA_VALUE: "NoData"}
CLASS_COLORS = {0: (34, 85, 34), 1: (102, 153, 51), 2: (204, 153, 0), 3: (0, 102, 51), 4: (204, 102, 153),
                5: (153, 102, 51), UNCLASSIFIED_VALUE: (160, 160, 160), NODATA_VALUE: (0, 0, 0)}

NATIVE_STATUSES = [pp.STATUS_OK, pp.STATUS_VOID, pp.STATUS_PARTIAL_NODATA, pp.STATUS_NEG_RULE, pp.STATUS_HIGH_RULE]
STATUS_CODE = {s: i for i, s in enumerate(NATIVE_STATUSES)}        # status rasters: 0 ok 1 void 2 partial 3 neg 4 high
ROW_STATUS_OK = "ok"
ROW_STATUS_COARSE_INVALID = "coarse_invalid"
ROW_STATUS_NATIVE_COARSER = "native_coarser_than_target"

PREDICT_SPY = None   # tests: callable(context: dict, X: ndarray) called with EVERY model input before predict_proba

logger = logging.getLogger("classify_hypercube_v_1_1_0")


def res_label(t):
    return "native" if t is None else f"{int(t)}m"


def safe_name(label):
    """Folder-safe name (same rule as the control notebooks)."""
    return (label.replace(" ", "_").replace("(", "").replace(")", "")
                 .replace("~", "").replace("/", "_").replace("×", "x"))


def md5(path):
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


# ══════════════════════════════════════════════════════════════════════════════════════════════════
# WORKER (base_geo): cube I/O, preprocessing, aggregation. numpy / h5py / pyproj only.
# ══════════════════════════════════════════════════════════════════════════════════════════════════
def _preprocess_block(raw_block, wavelengths, canonical):
    """(bands, h, w) raw -> X (h, w, 369) float64, status (h, w) object (common.preprocessing)."""
    _, h, w = raw_block.shape
    X, status, _ = pp.preprocess_spectra(pp.cube_to_rows(raw_block), wavelengths, canonical)
    return X.reshape(h, w, X.shape[1]), status.reshape(h, w)


def _worker_versions():
    import h5py
    import pyproj
    return {"python": sys.version.split()[0], "numpy": np.__version__, "h5py": h5py.__version__,
            "pyproj": pyproj.__version__}


def worker_points(job):
    """Per row: native model input + the containing cell at every resolution (window reads)."""
    import h5py
    cube = Path(job["cube_path"])
    canonical = pp.load_canonical_wavelengths()
    g = pp.cube_grid(cube)
    fine = rs.fine_grid(g["easting"], g["northing"])
    grids = {t: rs.CoarseGrid(fine, t) for t in job["resolutions"]}
    rows = job["rows"]
    n = len(rows)
    xs, ys = pp.reproject_points([r["easting"] for r in rows], [r["northing"] for r in rows],
                                 pp.SAMPLE_CRS, g["crs_wkt"])
    pr, pc, inside = pp.point_to_pixel(xs, ys, g["easting"], g["northing"])
    out = {"row_id": np.array([r["row_id"] for r in rows], dtype=np.int64), "pix_row": pr, "pix_col": pc,
           "inside": inside, "x_cube": np.asarray(xs), "y_cube": np.asarray(ys),
           "native_X": np.full((n, len(canonical)), np.nan), "native_status": np.full(n, "outside", dtype="<U16")}
    for t, gr in grids.items():
        out[f"X_{t}"] = np.full((n, len(canonical)), np.nan)
        out[f"frac_{t}"] = np.full(n, np.nan)
        out[f"nonvoid_{t}"] = np.full(n, np.nan)
        out[f"cell_row_{t}"] = np.full(n, -1, dtype=np.int64)
        out[f"cell_col_{t}"] = np.full(n, -1, dtype=np.int64)
        out[f"counts_{t}"] = np.zeros((n, len(NATIVE_STATUSES)), dtype=np.int64)
        out[f"window_{t}"] = np.zeros((n, 4), dtype=np.int64)
    cells = {t: gr.cell_of(xs, ys) for t, gr in grids.items()}
    # order rows by storage tile so the chunk cache is re-used
    order = sorted(range(n), key=lambda i: (pr[i] // 256, pc[i] // 256, pr[i], pc[i]))
    with h5py.File(cube, "r", rdcc_nbytes=H5_CACHE_BYTES, rdcc_nslots=1_000_003, rdcc_w0=1.0) as f:
        ds = f["reflectance/reflectance"]
        for i in order:
            if not inside[i]:
                continue
            r0, r1, c0, c1 = pr[i], pr[i] + 1, pc[i], pc[i] + 1
            for t, gr in grids.items():
                I, J, ins = cells[t][0][i], cells[t][1][i], cells[t][2][i]
                if not ins:
                    continue
                a, b = gr.fine_rows([I])
                c, d = gr.fine_cols([J])
                out[f"window_{t}"][i] = (a, b, c, d)
                r0, r1, c0, c1 = min(r0, a), max(r1, b), min(c0, c), max(c1, d)
            Xw, sw = _preprocess_block(ds[:, r0:r1, c0:c1], g["wavelengths"], canonical)
            out["native_X"][i] = Xw[pr[i] - r0, pc[i] - c0]
            out["native_status"][i] = sw[pr[i] - r0, pc[i] - c0]
            valid, nonvoid = sw == pp.STATUS_OK, sw != pp.STATUS_VOID
            for t, gr in grids.items():
                I, J, ins = cells[t][0][i], cells[t][1][i], cells[t][2][i]
                if not ins:
                    continue
                mean, frac = rs.aggregate(Xw, valid, gr, [I], [J], r0, c0)
                out[f"X_{t}"][i] = mean[0, 0]
                out[f"frac_{t}"][i] = frac[0, 0]
                out[f"nonvoid_{t}"][i] = rs.area_fraction(nonvoid, gr, [I], [J], r0, c0)[0, 0]
                out[f"cell_row_{t}"][i], out[f"cell_col_{t}"][i] = I, J
                out[f"counts_{t}"][i] = [rs.pixel_counts(sw == s, gr, [I], [J], r0, c0)[0, 0] for s in NATIVE_STATUSES]
    info = {"scid": job["scid"], "cube_file": cube.name, "crs_wkt": g["crs_wkt"], "fine_grid": fine,
            "grids": {str(t): gr.describe() for t, gr in grids.items()}, "versions": _worker_versions()}
    return out, info


def worker_map(job):
    """Full cube: native X (float32 memmap; exact), status raster, and every coarse grid (float64 memmaps)."""
    import h5py
    cube = Path(job["cube_path"])
    hd = Path(job["handoff_dir"])
    hd.mkdir(parents=True, exist_ok=True)
    canonical = pp.load_canonical_wavelengths()
    g = pp.cube_grid(cube)
    fine = rs.fine_grid(g["easting"], g["northing"])
    ny, nx, nb = fine["ny"], fine["nx"], len(canonical)
    Xn = np.lib.format.open_memmap(hd / "native_X.npy", mode="w+", dtype=np.float32, shape=(ny, nx, nb))
    st = np.lib.format.open_memmap(hd / "native_status.npy", mode="w+", dtype=np.uint8, shape=(ny, nx))
    t0 = time.time()
    with h5py.File(cube, "r") as f:
        ds = f["reflectance/reflectance"]
        step = ds.chunks[1] if ds.chunks else 256
        for r0 in range(0, ny, step):
            r1 = min(ny, r0 + step)
            Xb, sb = _preprocess_block(ds[:, r0:r1, :], g["wavelengths"], canonical)
            assert np.array_equal(Xb.astype(np.float32).astype(np.float64), Xb, equal_nan=True)  # float32 is exact
            Xn[r0:r1] = Xb.astype(np.float32)
            code = np.zeros(sb.shape, dtype=np.uint8)
            for s, c in STATUS_CODE.items():
                code[sb == s] = c
            st[r0:r1] = code
            print(f"    read rows {r0}-{r1} of {ny} ({time.time() - t0:.0f}s)", flush=True)
    Xn.flush()
    st.flush()
    t_read = time.time() - t0
    grids = {}
    for t in job["resolutions"]:
        gr = rs.CoarseGrid(fine, t)
        grids[str(t)] = gr.describe()
        Xc = np.lib.format.open_memmap(hd / f"X_{t}.npy", mode="w+", dtype=np.float64, shape=(gr.n_rows, gr.n_cols, nb))
        fr = np.lib.format.open_memmap(hd / f"frac_{t}.npy", mode="w+", dtype=np.float64, shape=(gr.n_rows, gr.n_cols))
        nv = np.lib.format.open_memmap(hd / f"nonvoid_{t}.npy", mode="w+", dtype=np.float64, shape=(gr.n_rows, gr.n_cols))
        rows_per = max(1, int(256 // max(1.0, gr.target / fine["dy"])))      # ~256 fine rows per group
        cols = np.arange(gr.n_cols)
        for I0 in range(0, gr.n_rows, rows_per):
            I = np.arange(I0, min(gr.n_rows, I0 + rows_per))
            a, b = gr.fine_rows(I)
            Xf = np.asarray(Xn[a:b], dtype=np.float64)
            sf = np.asarray(st[a:b])
            mean, frac = rs.aggregate(Xf, sf == STATUS_CODE[pp.STATUS_OK], gr, I, cols, a, 0)
            Xc[I[0]:I[-1] + 1] = mean
            fr[I[0]:I[-1] + 1] = frac
            nv[I[0]:I[-1] + 1] = rs.area_fraction(sf != STATUS_CODE[pp.STATUS_VOID], gr, I, cols, a, 0)
        Xc.flush()
        fr.flush()
        nv.flush()
        print(f"    aggregated {t} m: {gr.n_rows} x {gr.n_cols} cells ({time.time() - t0:.0f}s)", flush=True)
    info = {"scid": job["scid"], "cube_file": cube.name, "crs_wkt": g["crs_wkt"], "fine_grid": fine, "grids": grids,
            "versions": _worker_versions(), "seconds_read_preprocess": round(t_read, 1),
            "seconds_total": round(time.time() - t0, 1)}
    # pixel lookup of the table rows in this cube (gate + map rows), same functions as points mode
    rows = job["rows"]
    if rows:
        xs, ys = pp.reproject_points([r["easting"] for r in rows], [r["northing"] for r in rows],
                                     pp.SAMPLE_CRS, g["crs_wkt"])
        pr, pc, inside = pp.point_to_pixel(xs, ys, g["easting"], g["northing"])
        cells = {}
        for t in job["resolutions"]:
            I, J, ins = rs.CoarseGrid(fine, t).cell_of(xs, ys)
            cells[str(t)] = {"row": I.tolist(), "col": J.tolist(), "inside": ins.tolist()}
        info["rows"] = {"row_id": [r["row_id"] for r in rows], "pix_row": pr.tolist(), "pix_col": pc.tolist(),
                        "inside": inside.tolist(), "cells": cells}
    return info


def worker_main(job_path):
    jobs = json.loads(Path(job_path).read_text())
    for job in jobs:
        t0 = time.time()
        print(f"[worker] {job['mode']} {job['scid']} ({len(job['rows'])} rows)", flush=True)
        if job["mode"] == "points":
            out, info = worker_points(job)
            np.savez(Path(job["handoff_dir"]) / f"{job['scid']}_points.npz", **out)
        else:
            info = worker_map(job)
        info["seconds"] = round(time.time() - t0, 1)
        (Path(job["handoff_dir"]) / f"{job['scid']}_{job['mode']}_info.json").write_text(json.dumps(info))
        print(f"[worker] done {job['scid']} in {info['seconds']} s", flush=True)


# ══════════════════════════════════════════════════════════════════════════════════════════════════
# DRIVER (BioScape_SK_202511)
# ══════════════════════════════════════════════════════════════════════════════════════════════════
def setup_logging(out_dir):
    logger.setLevel(logging.DEBUG)
    logger.handlers.clear()
    logger.propagate = False
    fmt = logging.Formatter("%(message)s")
    fh = logging.FileHandler(out_dir / "run_log.txt", encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    ch.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(ch)


def git_state():
    def _g(*a):
        try:
            r = subprocess.run(["git", *a], cwd=REPO, capture_output=True, text=True, timeout=30)
            return r.stdout.rstrip() if r.returncode == 0 else f"unavailable: {r.stderr.strip()[:200]}"
        except Exception as exc:   # noqa: BLE001
            return f"unavailable: {exc}"
    status = _g("status", "--porcelain")
    lines = [] if status.startswith("unavailable") else [l for l in status.splitlines() if l.strip()]
    script_rel = Path(__file__).resolve().relative_to(REPO).as_posix()
    return {"commit": _g("rev-parse", "HEAD"), "working_tree_clean": None if status.startswith("unavailable") else not lines,
            "status_at_start": lines, "script_tracked_and_unmodified":
                not any(script_rel in l for l in lines) and _g("ls-files", script_rel) == script_rel}


# ── Models ────────────────────────────────────────────────────────────────────────────────────────
def load_models(representations, fits):
    """Load + verify every (representation, fit) Pipeline. Returns ({(rep, fit): pipeline}, check records)."""
    import joblib
    import pandas as pd
    rm = json.loads((MODEL_RUN_DIR / "run_metadata.json").read_text(encoding="utf-8"))
    assert rm["git_commit"] == EXPECTED_MODEL_COMMIT, rm["git_commit"]
    assert rm["git_working_tree_clean"] is True
    # band list: run copy == common copy == run_metadata md5; same wavelengths; 369 bands
    run_bands, common_bands = MODEL_RUN_DIR / "canonical_bands_v03.json", pp.CANONICAL_BANDS_PATH
    assert md5(run_bands) == md5(common_bands) == rm["canonical_bands_md5"], "canonical band file mismatch"
    canon = pp.load_canonical_wavelengths()
    assert np.array_equal(canon, pp.load_canonical_wavelengths(run_bands)) and len(canon) == rm["n_bands"] == 369
    assert rm["preprocessing_version"] == pp.PREPROCESSING_VERSION
    man = pd.read_csv(MODEL_RUN_DIR / "pipelines_manifest.csv")
    chk = pd.read_csv(MODEL_RUN_DIR / "pipelines_check.csv")
    results = json.loads((MODEL_RUN_DIR / "results.json").read_text(encoding="utf-8"))
    fold_man = None
    if any(f != "final" for f in fits):
        fold_meta = json.loads((FOLD_PIPELINES_DIR / "fold_pipelines_metadata.json").read_text())
        assert fold_meta["all_passed"] and fold_meta["source_run_commit"] == EXPECTED_MODEL_COMMIT
        fold_man = pd.read_csv(FOLD_PIPELINES_DIR / "fold_pipelines_manifest.csv")
    fit_records = json.loads((MODEL_RUN_DIR / "fit_records.json").read_text(encoding="utf-8"))
    models, records = {}, []
    for rep in representations:
        for fit in fits:
            if fit == "final":
                m = man[(man.variant == rep) & (man.config == RF_CONFIG)]
                assert len(m) == 1, (rep, fit)
                path, exp_md5 = MODEL_RUN_DIR / m.path.iloc[0], m.md5.iloc[0]
            else:
                m = fold_man[(fold_man.variant == rep) & (fold_man.fit == fit)]
                assert len(m) == 1 and bool(m.passed.iloc[0]), (rep, fit)
                path, exp_md5 = FOLD_PIPELINES_DIR / m.path.iloc[0], m.md5.iloc[0]
            got = md5(path)
            if got != exp_md5:
                raise RuntimeError(f"md5 mismatch for {rep} / {fit}: {path} {got} != manifest {exp_md5}")
            pipe = joblib.load(path)
            steps = " -> ".join(f"{n}:{'passthrough' if s == 'passthrough' else type(s).__name__}" for n, s in pipe.steps)
            rf = pipe.named_steps["rf"]
            assert list(rf.classes_) == CLASS_IDS, (rep, fit)
            n_feat_expected = results[rep][RF_CONFIG]["test_score"]["n_features"]
            fr = fit_records[rep][fit]
            # control_16 fingerprint of this fit's RF (rf_fingerprint of the notebook)
            h = hashlib.sha256()
            for est in rf.estimators_:
                t = est.tree_
                for a in (t.children_left, t.children_right, t.feature, t.threshold, t.value):
                    h.update(np.ascontiguousarray(a).tobytes())
            rec = {"representation": rep, "fit": fit, "path": str(path), "md5": got, "md5_ok": True, "steps": steps,
                   "rf_n_features_in": int(rf.n_features_in_), "fingerprint_ok": h.hexdigest() == fr["fingerprints"][RF_CONFIG]}
            if fit == "final":
                c = chk[(chk.variant == rep) & (chk.config == RF_CONFIG)].iloc[0]
                rec["steps_ok"] = steps == c.steps
                rec["n_features_ok"] = int(rf.n_features_in_) == int(n_feat_expected)
            else:
                rec["steps_ok"] = True
                rec["n_features_ok"] = int(rf.n_features_in_) == int(fr["representation_output_features"])
            out = pipe.predict_proba(np.zeros((1, len(canon))))     # accepts 369 canonical bands
            assert out.shape == (1, 6)
            if not (rec["steps_ok"] and rec["n_features_ok"] and rec["fingerprint_ok"]):
                raise RuntimeError(f"model check failed: {rec}")
            models[(rep, fit)] = pipe
            records.append(rec)
    return models, records, rm


def reproduction_check(models, table, split, src_cols, src_wl, canon):
    """predict_proba on the evaluation rows rebuilt from the table == predictions.csv.gz (bit-identical)."""
    import pandas as pd
    preds = pd.read_csv(MODEL_RUN_DIR / "predictions.csv.gz")
    preds = preds[preds.rf_config == RF_CONFIG]
    tab = table.set_index("row_id")
    out = []
    for (rep, fit), pipe in models.items():
        ref = preds[(preds.representation == rep) & (preds.fit == fit)]
        X, status, _ = pp.preprocess_spectra(tab.loc[ref.row_id.values, src_cols].values, src_wl, canon)
        assert (status == pp.STATUS_OK).all()
        prob = pipe.predict_proba(X)
        ok = np.array_equal(prob, ref[[f"prob_{c}" for c in CLASS_IDS]].values)
        out.append({"representation": rep, "fit": fit, "n_rows": len(ref), "bit_identical": bool(ok)})
        if not ok:
            raise RuntimeError(f"reproduction failed for {rep} / {fit}: pipeline != predictions.csv")
    return out


# ── Table / split ─────────────────────────────────────────────────────────────────────────────────
def load_table_and_split():
    import pandas as pd
    table = pd.read_csv(TABLE_PATH, low_memory=False)
    split = json.loads(SPLIT_PATH.read_text())
    assert md5(TABLE_PATH) == split["table_md5"]
    src_cols = [c for c in table.columns if _is_float(c)]
    src_wl = np.array([float(c) for c in src_cols])
    rows = pd.DataFrame(split["rows"])
    # full-precision point coordinates from the shapefile geometry (see SHAPEFILE)
    import geopandas as gpd
    shp = gpd.read_file(SHAPEFILE)
    if shp.crs.to_epsg() != 32734:
        raise ValueError(f"unexpected shapefile CRS {shp.crs}")
    # The shapefile is a spatial join (one record per point x cube). build_training_table_v01 set row_id = record
    # index and looked up each row at ITS record's geometry; v05 kept those row_ids and appended row_id 6319 (moved
    # point 496 in a new cube), which takes its point's geometry. Same here, with the key asserted.
    rec = pd.DataFrame({"row_id": np.arange(len(shp)), "TARGET_FID_shp": shp.TARGET_FID.values,
                        "scid_shp": shp.scid.values, "x_geom": shp.geometry.x.values, "y_geom": shp.geometry.y.values})
    table = table.merge(rec, on="row_id", how="left")
    extra = table.x_geom.isna()
    if extra.any():
        by_fid = rec.groupby("TARGET_FID_shp")[["x_geom", "y_geom"]].first()
        table.loc[extra, "x_geom"] = table.loc[extra, "TARGET_FID"].map(by_fid.x_geom).values
        table.loc[extra, "y_geom"] = table.loc[extra, "TARGET_FID"].map(by_fid.y_geom).values
    keyed = ~extra
    if not (table.loc[keyed, "TARGET_FID_shp"].astype(int) == table.loc[keyed, "TARGET_FID"]).all():
        raise ValueError("table row_id -> shapefile record mapping broken (TARGET_FID differs)")
    sc = table.loc[keyed & table.scid.notna()]
    if not (sc.scid_shp.astype(str) == sc.scid.astype(str)).all():
        raise ValueError("table row_id -> shapefile record mapping broken (scid differs)")
    has = table.pixel_row.notna()
    if table.loc[has, "x_geom"].isna().any():
        raise ValueError("table rows with a pixel but no shapefile geometry")
    dev = np.hypot(table.loc[has, "x_geom"] - table.loc[has, "easting"], table.loc[has, "y_geom"] - table.loc[has, "northing"])
    if dev.max() >= COORD_TOLERANCE_M:
        raise ValueError(f"shapefile geometry differs from the table easting/northing by up to {dev.max():.4f} m")
    return table, split, rows, src_cols, src_wl


def _is_float(c):
    try:
        float(c)
        return True
    except ValueError:
        return False


def fit_of_fold(fold):
    return "final" if int(fold) == 0 else f"cv{int(fold)}"


# ── Worker launch ─────────────────────────────────────────────────────────────────────────────────
def run_worker(jobs, handoff_dir, tag):
    job_path = handoff_dir / f"job_{tag}.json"
    job_path.write_text(json.dumps(jobs))
    cmd = [str(BASE_GEO_PYTHON), "-u", str(Path(__file__).resolve()), "--worker", str(job_path)]
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    logger.info(f"  worker: {len(jobs)} cube job(s) in base_geo")
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env, cwd=str(REPO))
    for line in proc.stdout:
        line = line.rstrip()
        if line and "GDAL_DATA" not in line:
            (logger.info if line.startswith("[worker]") else logger.debug)(f"    {line}")
    if proc.wait() != 0:
        raise RuntimeError(f"worker failed (exit {proc.returncode}); see run_log.txt")


# ── Parity gate ───────────────────────────────────────────────────────────────────────────────────
def parity_gate(gate_rows, native_X, native_status, pix_row, pix_col, src_cols, src_wl, canon, scid):
    """Every table row of the cube: pixel, status and native model input == preprocess_spectra(table row).

    gate_rows: table rows (DataFrame) in the same order as native_X / native_status / pix_row / pix_col.
    Returns a per-status count dict. Raises RuntimeError on the first mismatch.
    """
    Xt, st, _ = pp.preprocess_spectra(gate_rows[src_cols].values, src_wl, canon)
    expected_status = np.where(gate_rows.status.values == pp.STATUS_EXCLUDED_SAMPLE,
                               gate_rows.spectral_status.values, gate_rows.status.values)
    counts = {}
    for i in range(len(gate_rows)):
        rid = int(gate_rows.row_id.values[i])
        if (pix_row[i], pix_col[i]) != (int(gate_rows.pixel_row.values[i]), int(gate_rows.pixel_col.values[i])):
            raise RuntimeError(f"PARITY GATE FAILED: row_id {rid} in {scid}: pixel ({pix_row[i]}, {pix_col[i]}) != "
                               f"table ({gate_rows.pixel_row.values[i]}, {gate_rows.pixel_col.values[i]})")
        if expected_status[i] == pp.STATUS_OUT_OF_EXTENT:
            # v_1_1_1: a table row kept with status out_of_extent (v05: moved point 496's old pair, row 962) has no
            # spectrum; it must lie OUTSIDE the cube grid here too. Nothing reaches a model from it.
            if native_status[i] != "outside":
                raise RuntimeError(f"PARITY GATE FAILED: row_id {rid} in {scid}: table status out_of_extent but the "
                                   f"point is inside the cube grid (status {native_status[i]!r})")
            counts[pp.STATUS_OUT_OF_EXTENT] = counts.get(pp.STATUS_OUT_OF_EXTENT, 0) + 1
            continue
        if not (native_status[i] == expected_status[i] == st[i]):
            raise RuntimeError(f"PARITY GATE FAILED: row_id {rid} in {scid}: cube status {native_status[i]!r}, "
                               f"table status {expected_status[i]!r}, preprocess(table) {st[i]!r}")
        same = (np.array_equal(native_X[i], Xt[i]) if st[i] == pp.STATUS_OK
                else np.array_equal(native_X[i], Xt[i], equal_nan=True))
        if not same:
            d = np.nanmax(np.abs(native_X[i] - Xt[i]))
            raise RuntimeError(f"PARITY GATE FAILED: row_id {rid} in {scid}: native model input differs from "
                               f"preprocess_spectra(table row) (max |diff| {d:.3g}); aborting")
        counts[str(gate_rows.status.values[i])] = counts.get(str(gate_rows.status.values[i]), 0) + 1
    return counts


# ── Prediction ────────────────────────────────────────────────────────────────────────────────────
def predict(pipe, X, context):
    """The ONLY place a model sees data. X: (n, 369) float64 canonical bands of valid pixels / cells."""
    X = np.ascontiguousarray(X, dtype=np.float64)
    if X.ndim != 2 or X.shape[1] != 369:
        raise ValueError(f"model input must be (n, 369), got {X.shape}")
    if not np.isfinite(X).all():
        raise RuntimeError(f"non-finite model input in {context}")
    if PREDICT_SPY is not None:
        PREDICT_SPY(context, X)
    return pipe.predict_proba(X)


# ── Accuracy ──────────────────────────────────────────────────────────────────────────────────────
def metric_rows(y_true, prob):
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, precision_score, recall_score
    import warnings
    y_pred = np.asarray(CLASS_IDS)[np.argmax(prob, axis=1)]
    with warnings.catch_warnings():   # BA warns when a predicted class is absent from y_true (small subsets)
        warnings.filterwarnings("ignore", message="y_pred contains classes not in y_true")
        ba = balanced_accuracy_score(y_true, y_pred)
    m = {"OA": accuracy_score(y_true, y_pred), "BA": ba,
         "macro_F1": f1_score(y_true, y_pred, labels=CLASS_IDS, average="macro", zero_division=0)}
    p = precision_score(y_true, y_pred, labels=CLASS_IDS, average=None, zero_division=0)
    r = recall_score(y_true, y_pred, labels=CLASS_IDS, average=None, zero_division=0)
    per_class = [{"class_id": c, "class": CLASS_NAMES[c], "precision": float(p[k]), "recall": float(r[k]),
                  "support": int((np.asarray(y_true) == c).sum())} for k, c in enumerate(CLASS_IDS)]
    return m, per_class


def accuracy_tables(pred_df):
    """Per fit x resolution x representation x subset x level (row / point). Descriptive only."""
    import pandas as pd
    summ, per_class = [], []
    pcols = [f"prob_{c}" for c in CLASS_IDS]
    ev = pred_df[pred_df.predicted.notna()]
    subsets = [("all", lambda d: d)]
    subsets.append(("excl_native_coarser", lambda d: d[d.status != ROW_STATUS_NATIVE_COARSER]))
    for (fit, res, rep), d0 in ev.groupby(["fit", "resolution", "representation"], sort=False):
        for sub, fn in subsets:
            if sub != "all" and res != "10m":
                continue
            d = fn(d0)
            if not len(d):
                continue
            cells = d[["scid", "coarse_row", "coarse_col"]].drop_duplicates()
            base = {"fit": fit, "eval_set": "holdout" if fit == "final" else "cv_val", "resolution": res,
                    "representation": rep, "subset": sub, "n_rows": len(d), "n_points": d.TARGET_FID.nunique(),
                    "n_cubes": d.scid.nunique(), "n_unique_cells": len(cells),
                    "n_rows_native_coarser": int((d.status == ROW_STATUS_NATIVE_COARSER).sum())}
            m, pc = metric_rows(d.true.values, d[pcols].values)
            summ.append({**base, "level": "row", **m})
            per_class += [{**base, "level": "row", **x} for x in pc]
            gp = d.groupby("TARGET_FID")
            pp_prob = gp[pcols].mean()
            pp_true = gp.true.first()
            m, pc = metric_rows(pp_true.loc[pp_prob.index].values, pp_prob.values)
            summ.append({**base, "level": "point", **m})
            per_class += [{**base, "level": "point", **x} for x in pc]
    summ = pd.DataFrame(summ)
    per_class = pd.DataFrame(per_class)
    # CV aggregate (Chapter 3 convention: mean +- sample SD over cv1-4), next to the holdout value
    cv = summ[summ.eval_set == "cv_val"]
    agg = []
    for key, d in cv.groupby(["resolution", "representation", "subset", "level"], sort=False):
        if len(d) < 2:
            continue
        rec = dict(zip(["resolution", "representation", "subset", "level"], key))
        rec["n_folds"] = len(d)
        for k in ["n_rows", "n_points", "n_unique_cells"]:
            rec[f"{k}_total"] = int(d[k].sum())
        for k in ["OA", "BA", "macro_F1"]:
            rec[f"{k}_cv_mean"] = float(d[k].mean())
            rec[f"{k}_cv_sd"] = float(d[k].std(ddof=1))
        h = summ[(summ.fit == "final") & (summ.resolution == key[0]) & (summ.representation == key[1])
                 & (summ.subset == key[2]) & (summ.level == key[3])]
        for k in ["OA", "BA", "macro_F1", "n_rows", "n_points", "n_unique_cells"]:
            rec[f"{k}_holdout"] = h[k].iloc[0] if len(h) else np.nan
        agg.append(rec)
    return summ, per_class, pd.DataFrame(agg)


# ── Points mode ───────────────────────────────────────────────────────────────────────────────────
def run_points(args, out_dir, handoff, models, table, split_rows, src_cols, src_wl, canon, cubes, meta):
    import pandas as pd
    resolutions = [None] + list(args.resolutions)
    eval_rows = split_rows[split_rows.fold.isin(args.eval_folds)].copy()
    eval_rows["fit"] = eval_rows.fold.map(fit_of_fold)
    has_pixel = table.pixel_row.notna() & table.pixel_col.notna()
    jobs = []
    for scid, path in cubes.items():
        gate = table[(table.scid == scid) & has_pixel]
        if not (eval_rows.scid == scid).any():
            continue
        jobs.append({"mode": "points", "scid": scid, "cube_path": str(path), "handoff_dir": str(handoff),
                     "resolutions": list(args.resolutions),
                     "rows": [{"row_id": int(r.row_id), "easting": float(r.x_geom), "northing": float(r.y_geom)}
                              for r in gate.itertuples()]})
    meta["cubes_processed"] = [j["scid"] for j in jobs]
    logger.info(f"points mode: {len(jobs)} cube(s) with evaluation rows; "
                f"{sum(len(j['rows']) for j in jobs)} table rows with a pixel (parity gate); "
                f"{int(eval_rows.scid.isin(meta['cubes_processed']).sum())} evaluation rows")
    t0 = time.time()
    run_worker(jobs, handoff, "points")
    meta["seconds_worker"] = round(time.time() - t0, 1)

    # ── parity gate on ALL cubes before any prediction
    data, gate_counts, infos = {}, {}, {}
    for j in jobs:
        scid = j["scid"]
        npz = dict(np.load(handoff / f"{scid}_points.npz"))
        infos[scid] = json.loads((handoff / f"{scid}_points_info.json").read_text())
        gate = table.set_index("row_id").loc[npz["row_id"]].reset_index()
        gate_counts[scid] = parity_gate(gate, npz["native_X"], npz["native_status"], npz["pix_row"], npz["pix_col"],
                                        src_cols, src_wl, canon, scid)
        data[scid] = npz
    n_gate = sum(sum(c.values()) for c in gate_counts.values())
    logger.info(f"PARITY GATE PASSED: {n_gate} table rows in {len(jobs)} cube(s) bit-identical "
                f"(by status: {pd.DataFrame(gate_counts).fillna(0).sum(axis=1).astype(int).to_dict()})")
    meta["parity_gate"] = {"passed": True, "n_rows": n_gate, "per_cube_status_counts": gate_counts}

    # ── assemble the (row, resolution) inputs
    recs, feats = [], {}
    for scid, npz in data.items():
        info = infos[scid]
        idx = {int(r): k for k, r in enumerate(npz["row_id"])}
        ev = eval_rows[eval_rows.scid == scid]
        for r in ev.itertuples():
            k = idx[int(r.row_id)]
            for t in resolutions:
                lab = res_label(t)
                if t is None:
                    x, frac, cell = npz["native_X"][k], 1.0, (int(npz["pix_row"][k]), int(npz["pix_col"][k]))
                    status = ROW_STATUS_OK if npz["native_status"][k] == pp.STATUS_OK else str(npz["native_status"][k])
                    nonvoid, counts = np.nan, None
                else:
                    x, frac = npz[f"X_{t}"][k], float(npz[f"frac_{t}"][k])
                    cell = (int(npz[f"cell_row_{t}"][k]), int(npz[f"cell_col_{t}"][k]))
                    nonvoid, counts = float(npz[f"nonvoid_{t}"][k]), npz[f"counts_{t}"][k]
                    identity = info["grids"][str(t)]["identity_native_coarser"]
                    if frac < args.min_valid_fraction or not np.isfinite(frac):
                        status = ROW_STATUS_COARSE_INVALID
                    else:
                        status = ROW_STATUS_NATIVE_COARSER if identity else ROW_STATUS_OK
                rec = {"row_id": int(r.row_id), "TARGET_FID": int(r.TARGET_FID), "scid": scid, "fold": int(r.fold),
                       "fit": r.fit, "resolution": lab, "native_res_m": round(info["fine_grid"]["dx"], 3),
                       "true": int(r.class_id), "coarse_valid_fraction": frac, "coarse_nonvoid_fraction": nonvoid,
                       "coarse_row": cell[0], "coarse_col": cell[1], "status": status}
                for s_i, s in enumerate(NATIVE_STATUSES):
                    rec[f"cell_px_{s}"] = int(counts[s_i]) if counts is not None else np.nan
                recs.append(rec)
                if status in (ROW_STATUS_OK, ROW_STATUS_NATIVE_COARSER):
                    feats[(int(r.row_id), lab)] = x
    base = pd.DataFrame(recs)

    # ── one predict_proba per (model, resolution)
    pairing = meta["model_run"]["phase3_pairing"]
    out = []
    for (rep, fit), pipe in models.items():
        for t in resolutions:
            lab = res_label(t)
            b = base[(base.fit == fit) & (base.resolution == lab)].copy()
            b["representation"], b["config"] = rep, RF_CONFIG
            b["natural_pairing"] = pairing.get(rep) == f"{int(t)} m" if t is not None else False
            use = b.status.isin([ROW_STATUS_OK, ROW_STATUS_NATIVE_COARSER]).values
            prob = np.full((len(b), 6), np.nan)
            if use.any():
                X = np.stack([feats[(rid, lab)] for rid in b.row_id.values[use]])
                prob[use] = predict(pipe, X, {"mode": "points", "representation": rep, "fit": fit, "resolution": lab,
                                              "row_id": b.row_id.values[use], "scid": b.scid.values[use],
                                              "status": b.status.values[use],
                                              "frac": b.coarse_valid_fraction.values[use]})
            for c in CLASS_IDS:
                b[f"prob_{c}"] = prob[:, c]
            b["predicted"] = np.where(use, np.argmax(np.nan_to_num(prob, nan=-1), axis=1), np.nan)
            out.append(b)
    pred = pd.concat(out, ignore_index=True)
    cols = ["row_id", "TARGET_FID", "scid", "fold", "fit", "resolution", "native_res_m", "representation", "config",
            "natural_pairing", "true", "predicted"] + [f"prob_{c}" for c in CLASS_IDS] + \
           ["coarse_valid_fraction", "coarse_nonvoid_fraction", "coarse_row", "coarse_col", "status"] + \
           [f"cell_px_{s}" for s in NATIVE_STATUSES]
    pred = pred[cols]
    pred.to_csv(out_dir / "predictions_rows.csv", index=False)
    logger.info(f"wrote predictions_rows.csv: {len(pred)} rows")

    # ── rule counts per cube x resolution (evaluated cells; full-cube counts come from map mode)
    rc = []
    b1 = base.drop_duplicates(["scid", "resolution", "coarse_row", "coarse_col"])
    for (scid, lab), d in b1.groupby(["scid", "resolution"], sort=False):
        rec = {"scid": scid, "resolution": lab, "scope": "evaluated cells (points mode)",
               "n_eval_rows": int(((base.scid == scid) & (base.resolution == lab)).sum()), "n_unique_cells": len(d)}
        if lab == "native":
            for s in NATIVE_STATUSES:
                rec[f"px_{s}"] = int(gate_counts[scid].get(s, 0))
            rec["note"] = "native: table rows of this cube by table status (parity gate)"
        else:
            for s in NATIVE_STATUSES:
                rec[f"px_{s}"] = int(d[f"cell_px_{s}"].sum())
            f = d.coarse_valid_fraction.values
            rec[f"cells_invalid_at_{args.min_valid_fraction}"] = int((f < args.min_valid_fraction).sum())
            for s in SENSITIVITY_FRACTIONS:
                rec[f"cells_invalid_at_{s}"] = int((f < s).sum())
            rec["note"] = "px_* = fine pixels overlapping the evaluated cells, by native status"
        rc.append(rec)
    pd.DataFrame(rc).to_csv(out_dir / "rule_counts.csv", index=False)

    # ── validity flips at the sensitivity thresholds (evaluation rows; counts only)
    flips = []
    co = base[base.resolution != "native"]
    for (fit_, lab), d in co.groupby(["fit", "resolution"], sort=False):
        f = d.coarse_valid_fraction.values
        v = f >= args.min_valid_fraction
        for s in SENSITIVITY_FRACTIONS:
            w = f >= s
            ch = v != w
            flips.append({"fit": fit_, "resolution": lab, "threshold": s, "n_rows": len(d),
                          "rows_valid_at_decided": int(v.sum()), "rows_valid_at_threshold": int(w.sum()),
                          "rows_changing": int(ch.sum()),
                          "unique_cells_changing": int(d[ch][["scid", "coarse_row", "coarse_col"]].drop_duplicates().shape[0])})
    pd.DataFrame(flips).to_csv(out_dir / "validity_threshold_flips.csv", index=False)

    # ── native pixel size distribution of the evaluation rows
    nat = base[base.resolution == "native"]
    bins = [0, 3, 4.5, 5.5, 6, 7, 10, 20]
    dist = (nat.assign(native_res_bin=pd.cut(nat.native_res_m, bins).astype(str))
               .groupby(["fit", "native_res_bin"]).size().rename("n_rows").reset_index())
    dist.to_csv(out_dir / "native_pixel_size_distribution.csv", index=False)
    nat.native_res_m.describe().to_frame().T.assign(scope="all evaluation rows").to_csv(
        out_dir / "native_pixel_size_summary.csv", index=False)

    # ── accuracy (descriptive)
    summ, per_class, cvagg = accuracy_tables(pred)
    summ.to_csv(out_dir / "accuracy_summary.csv", index=False)
    per_class.to_csv(out_dir / "accuracy_per_class.csv", index=False)
    cvagg.to_csv(out_dir / "accuracy_cv_vs_holdout.csv", index=False)
    meta["n_eval_rows"] = int(len(nat))
    meta["n_eval_points"] = int(nat.TARGET_FID.nunique())
    meta["n_eval_rows_by_fit"] = nat.groupby("fit").size().to_dict()
    meta["grids"] = {scid: infos[scid]["grids"] for scid in infos}
    meta["fine_grids"] = {scid: infos[scid]["fine_grid"] for scid in infos}
    meta["worker_versions"] = next(iter(infos.values()))["versions"] if infos else None
    meta["worker_seconds_per_cube"] = {scid: infos[scid].get("seconds") for scid in infos}
    if not args.keep_handoff:
        for scid in data:
            (handoff / f"{scid}_points.npz").unlink()
    return pred


# ── Map mode ──────────────────────────────────────────────────────────────────────────────────────
def write_classified(path, arr, transform, crs_wkt, dtype="uint8", nodata=NODATA_VALUE, colormap=True):
    import rasterio
    from rasterio.enums import ColorInterp
    from rasterio.transform import Affine
    prof = {"driver": "GTiff", "height": arr.shape[0], "width": arr.shape[1], "count": 1, "dtype": dtype,
            "crs": rasterio.crs.CRS.from_wkt(crs_wkt), "transform": Affine(*transform), "nodata": nodata,
            "compress": "deflate", "tiled": True}
    with rasterio.open(path, "w", **prof) as ds:
        ds.write(arr.astype(dtype), 1)
        if colormap:
            ds.write_colormap(1, CLASS_COLORS)
            ds.colorinterp = [ColorInterp.palette]
    if colormap:
        try:
            from osgeo import gdal
            gdal.UseExceptions()
            ds = gdal.Open(str(path), gdal.GA_Update)
            band = ds.GetRasterBand(1)
            rat = gdal.RasterAttributeTable()
            rat.CreateColumn("Value", gdal.GFT_Integer, gdal.GFU_MinMax)
            rat.CreateColumn("Class", gdal.GFT_String, gdal.GFU_Name)
            for k, (v, name) in enumerate(RAT_CLASS_NAMES.items()):
                rat.SetValueAsInt(k, 0, v)
                rat.SetValueAsString(k, 1, name)
            band.SetDefaultRAT(rat)
            band.FlushCache()
            ds = None
        except Exception as exc:   # noqa: BLE001
            logger.warning(f"  WARNING: no RAT for {Path(path).name}: {exc}")
        Path(path).with_name(Path(path).stem + "_legend.txt").write_text(
            "\n".join(f"{v} = {n}" for v, n in RAT_CLASS_NAMES.items()) + "\n")


def run_map(args, out_dir, handoff, models, table, split_rows, src_cols, src_wl, canon, cubes, meta):
    import pandas as pd
    has_pixel = table.pixel_row.notna() & table.pixel_col.notna()
    resolutions = list(args.resolutions)
    map_rows, rule_counts, gate_all = [], [], {}
    meta["map_cubes"] = {}
    for scid, path in cubes.items():
        tc = time.time()
        logger.info(f"\n[map] {scid}")
        gate = table[(table.scid == scid) & has_pixel]
        hd = handoff / f"{scid}_map"
        hd.mkdir(parents=True, exist_ok=False)
        job ={"mode": "map", "scid": scid, "cube_path": str(path), "handoff_dir": str(hd), "resolutions": resolutions,
               "rows": [{"row_id": int(r.row_id), "easting": float(r.x_geom), "northing": float(r.y_geom)}
                        for r in gate.itertuples()]}
        run_worker([job], hd, scid)
        info = json.loads((hd / f"{scid}_map_info.json").read_text())
        Xn = np.load(hd / "native_X.npy", mmap_mode="r")
        st = np.load(hd / "native_status.npy", mmap_mode="r")
        ny, nx = st.shape
        # parity gate: the native model input array itself, at the table rows' pixels
        if len(gate):
            ri = info["rows"]
            gate = gate.set_index("row_id").loc[ri["row_id"]].reset_index()
            pr, pc = np.array(ri["pix_row"]), np.array(ri["pix_col"])
            ins = np.array(ri["inside"], dtype=bool)
            nX = np.full((len(pr), Xn.shape[2]), np.nan)
            nX[ins] = np.asarray(Xn[pr[ins], pc[ins]], dtype=np.float64)
            inv = {c: s for s, c in STATUS_CODE.items()}
            nS = np.full(len(pr), "outside", dtype=object)
            nS[ins] = [inv[int(c)] for c in st[pr[ins], pc[ins]]]
            gate_all[scid] = parity_gate(gate, nX, nS, pr, pc, src_cols, src_wl, canon, scid)
            logger.info(f"  PARITY GATE PASSED: {len(gate)} table rows")
        cube_dir = out_dir / "maps" / scid
        cube_dir.mkdir(parents=True, exist_ok=True)
        fine = info["fine_grid"]
        nat_tf = (fine["dx"], 0.0, fine["x0"], 0.0, -fine["dy"], fine["y0"])
        # native status raster + counts
        stc = np.array(st)          # a copy, so no view keeps the memmap file open (Windows)
        write_classified(cube_dir / f"{scid}_native_status.tif", stc, nat_tf, info["crs_wkt"], nodata=None, colormap=False)
        rec = {"scid": scid, "resolution": "native", "scope": "full cube (map mode)", "n_cells": int(stc.size)}
        for s, c in STATUS_CODE.items():
            rec[f"px_{s}"] = int((stc == c).sum())
        rule_counts.append(rec)
        # which cells hold table rows (for map_rows.csv, the points == map comparison)
        rows_df = None
        if len(gate):
            rows_df = gate[["row_id", "TARGET_FID", "class_id", "status"]].copy()
            rows_df["pix_row"], rows_df["pix_col"] = pr, pc
            for t in resolutions:
                rows_df[f"cell_row_{t}"] = info["rows"]["cells"][str(t)]["row"]
                rows_df[f"cell_col_{t}"] = info["rows"]["cells"][str(t)]["col"]
        sel = {(rep, fit): pipe for (rep, fit), pipe in models.items() if fit in MAP_FITS}
        targets = [None] + resolutions
        for t in targets:
            lab = res_label(t)
            if t is None:
                shape, tf = (ny, nx), nat_tf
                valid = stc == STATUS_CODE[pp.STATUS_OK]
                nodata = stc == STATUS_CODE[pp.STATUS_VOID]
                getX = lambda a, b: np.asarray(Xn[a:b], dtype=np.float64)   # noqa: E731
                frac = None
            else:
                Xc = np.load(hd / f"X_{t}.npy", mmap_mode="r")
                frac = np.asarray(np.load(hd / f"frac_{t}.npy"))
                nonv = np.asarray(np.load(hd / f"nonvoid_{t}.npy"))
                shape = frac.shape
                gd = info["grids"][str(t)]
                tf = (gd["cell_x"], 0.0, gd["origin_x"], 0.0, -gd["cell_y"], gd["origin_y"])
                valid = frac >= args.min_valid_fraction
                nodata = (nonv <= 0) & ~valid
                getX = lambda a, b, Xc=Xc: np.asarray(Xc[a:b])               # noqa: E731
                write_classified(cube_dir / f"{scid}_{lab}_valid_fraction.tif", frac.astype(np.float32), tf,
                                 info["crs_wkt"], dtype="float32", nodata=-1.0, colormap=False)
                rec = {"scid": scid, "resolution": lab, "scope": "full cube (map mode)", "n_cells": int(frac.size),
                       "cells_valid": int(valid.sum()), "cells_unclassified": int((~valid & ~nodata).sum()),
                       "cells_nodata": int(nodata.sum()), "identity_native_coarser": gd["identity_native_coarser"]}
                for s in SENSITIVITY_FRACTIONS:
                    rec[f"cells_valid_at_{s}"] = int((frac >= s).sum())
                rule_counts.append(rec)
            classes = {k: np.full(shape, UNCLASSIFIED_VALUE, dtype=np.uint8) for k in sel}
            row_probs = {k: {} for k in sel}
            if rows_df is not None:
                rcell = (rows_df.pix_row.values, rows_df.pix_col.values) if t is None else \
                        (rows_df[f"cell_row_{t}"].values, rows_df[f"cell_col_{t}"].values)
            step = max(1, PREDICT_CHUNK // shape[1])
            for a in range(0, shape[0], step):
                b = min(shape[0], a + step)
                vm = valid[a:b]
                if not vm.any():
                    continue
                Xs = getX(a, b)[vm]
                for k, pipe in sel.items():
                    prob = predict(pipe, Xs, {"mode": "map", "representation": k[0], "fit": k[1], "resolution": lab,
                                              "scid": scid, "rows": (a, b), "valid_mask": vm,
                                              "frac": None if frac is None else frac[a:b][vm],
                                              "status": None if t is None else None})
                    blk = np.full(vm.shape, UNCLASSIFIED_VALUE, dtype=np.uint8)
                    blk[vm] = np.asarray(CLASS_IDS, dtype=np.uint8)[np.argmax(prob, axis=1)]
                    classes[k][a:b] = blk
                    if rows_df is not None:
                        # probabilities at the cells of table rows inside this strip
                        flat = np.full(vm.shape + (6,), np.nan)
                        flat[vm] = prob
                        inr = (rcell[0] >= a) & (rcell[0] < b)
                        for q in np.flatnonzero(inr):
                            row_probs[k][q] = flat[rcell[0][q] - a, rcell[1][q]]
            for k in sel:
                classes[k][nodata] = NODATA_VALUE
                rep_dir = cube_dir / safe_name(k[0])
                rep_dir.mkdir(exist_ok=True)
                write_classified(rep_dir / f"{scid}_{safe_name(k[0])}_{lab}_classified.tif", classes[k], tf, info["crs_wkt"])
                if rows_df is not None:
                    for q in range(len(rows_df)):
                        r = rows_df.iloc[q]
                        cr, cc = rcell[0][q], rcell[1][q]
                        inside_grid = 0 <= cr < shape[0] and 0 <= cc < shape[1]
                        pv = row_probs[k].get(q)
                        rec = {"row_id": int(r.row_id), "TARGET_FID": int(r.TARGET_FID), "scid": scid,
                               "table_status": r.status, "representation": k[0], "fit": k[1], "resolution": lab,
                               "true": int(r.class_id), "cell_row": int(cr), "cell_col": int(cc),
                               "map_class": int(classes[k][cr, cc]) if inside_grid else -1,
                               "valid_fraction": (np.nan if frac is None else float(frac[cr, cc])) if inside_grid else np.nan}
                        for c in CLASS_IDS:
                            rec[f"prob_{c}"] = np.nan if pv is None else float(pv[c])
                        map_rows.append(rec)
            logger.info(f"  {lab}: {int(valid.sum())} valid of {valid.size}; {len(sel)} model(s) -> GeoTIFF")
        meta["map_cubes"][scid] = {"worker": {k: info[k] for k in ("seconds_read_preprocess", "seconds_total")},
                                   "seconds_total": round(time.time() - tc, 1), "fine_grid": fine,
                                   "grids": info["grids"]}
        meta["worker_versions"] = info["versions"]
        # release every memmap reference before deleting (Windows refuses to delete open files)
        Xn = st = Xc = getX = None   # noqa: F841
        import gc
        gc.collect()
        if not args.keep_handoff:
            shutil.rmtree(hd)
        logger.info(f"  done {scid} in {time.time() - tc:.0f} s")
    pd.DataFrame(map_rows).to_csv(out_dir / "map_rows.csv", index=False)
    pd.DataFrame(rule_counts).to_csv(out_dir / "rule_counts.csv", index=False)
    meta["parity_gate"] = {"passed": True, "per_cube_status_counts": gate_all,
                           "n_rows": int(sum(sum(c.values()) for c in gate_all.values()))}


# ── Main ──────────────────────────────────────────────────────────────────────────────────────────
def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--worker", help=argparse.SUPPRESS)
    ap.add_argument("--mode", choices=["points", "map"], default="points")
    ap.add_argument("--cube-folder", type=Path, default=CUBE_FOLDER)
    ap.add_argument("--cubes", nargs="*", default=None, help="restrict to these scids")
    ap.add_argument("--out", type=Path, default=OUTPUT_BASE)
    ap.add_argument("--tag", default="")
    ap.add_argument("--resolutions", type=float, nargs="*", default=RESOLUTIONS_M)
    ap.add_argument("--representations", nargs="*", default=REPRESENTATIONS)
    ap.add_argument("--eval-folds", type=int, nargs="*", default=EVAL_FOLDS)
    ap.add_argument("--min-valid-fraction", type=float, default=MIN_VALID_FRACTION)
    ap.add_argument("--keep-handoff", action="store_true", help="keep the worker arrays (tests)")
    a = ap.parse_args(argv)
    a.resolutions = [int(r) if float(r).is_integer() else r for r in a.resolutions]
    return a


def run(argv=None):
    args = parse_args(argv)
    import pandas as pd
    import sklearn
    import joblib
    t_start = time.time()
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = args.out / f"{args.mode}_{args.tag + '_' if args.tag else ''}{stamp}"
    out_dir.mkdir(parents=True, exist_ok=False)
    handoff = out_dir / "_handoff"
    handoff.mkdir()
    setup_logging(out_dir)
    git = git_state()
    logger.info(f"{SCRIPT_VERSION} {args.mode} mode -> {out_dir}")
    logger.info(f"git {git['commit'][:8]} clean={git['working_tree_clean']} script tracked+unmodified="
                f"{git['script_tracked_and_unmodified']}")

    fits = sorted({fit_of_fold(f) for f in args.eval_folds}) if args.mode == "points" else MAP_FITS
    models, model_checks, rm = load_models(args.representations, fits)
    table, split, split_rows, src_cols, src_wl = load_table_and_split()
    canon = pp.load_canonical_wavelengths()
    repro = reproduction_check(models, table, split, src_cols, src_wl, canon)
    logger.info(f"models: {len(models)} Pipelines verified (md5, steps, n_features, fingerprints); "
                f"reproduction vs predictions.csv: {sum(r['bit_identical'] for r in repro)}/{len(repro)} bit-identical")

    all_cubes = {p.name[:22]: p for p in sorted(Path(args.cube_folder).glob("*.nc"))}
    skipped = {s: pp.excluded_cube_reason(s) for s in all_cubes if pp.excluded_cube_reason(s)}
    cubes = {s: p for s, p in all_cubes.items() if s not in skipped and (not args.cubes or s in args.cubes)}
    for s, why in skipped.items():
        logger.info(f"  SKIP {s}: EXCLUDED_CUBES ({why[:60]}...)")
    missing = sorted(set(split_rows[split_rows.fold.isin(args.eval_folds)].scid) - set(all_cubes))
    meta = {
        "script": SCRIPT_VERSION, "script_path": str(Path(__file__).resolve().relative_to(REPO)),
        "script_md5": md5(__file__), "resample_module": "common/resample_v01.py",
        "resample_version": rs.RESAMPLE_VERSION, "resample_md5": md5(rs.__file__),
        "mode": args.mode, "started": datetime.now().isoformat(timespec="seconds"), "git": git,
        "SEED": pp.SEED, "split_file": C.rel(SPLIT_PATH), "split_md5": md5(SPLIT_PATH),
        "split_random_state": split["split_random_state"], "split_random_state_rule": split["split_random_state_rule"],
        "table": C.rel(TABLE_PATH), "table_md5": split["table_md5"],
        "preprocessing_version": pp.PREPROCESSING_VERSION,
        "canonical_bands": str(pp.CANONICAL_BANDS_PATH.relative_to(REPO)), "canonical_bands_md5": md5(pp.CANONICAL_BANDS_PATH),
        "pixel_rules": {"neg_fraction_max": pp.NEG_FRACTION_MAX, "high_value_max": pp.HIGH_VALUE_MAX,
                        "void_value": pp.VOID_VALUE, "clipping": "none"},
        "excluded_cubes": pp.EXCLUDED_CUBES, "vegetation_mask": "none (user decision 2026-11-19)",
        "aggregation": {"method": "area-weighted mean over status-ok fine pixels; exact target grid anchored at the "
                                  "cube's outer top-left corner; no PSF",
                        "min_valid_fraction": args.min_valid_fraction, "sensitivity_fractions": list(SENSITIVITY_FRACTIONS),
                        "native_coarser_than_target": "native pixel used, row status native_coarser_than_target",
                        "resolutions_m": list(args.resolutions)},
        "model_run": {"folder": C.rel(MODEL_RUN_DIR), "commit": rm["git_commit"],
                      "phase3_pairing": {k: v for k, v in rm["sensor_simulation"]["phase3_pairing"].items() if k != "note"},
                      "fold_pipelines": C.rel(FOLD_PIPELINES_DIR) if fits != ["final"] else None,
                      "representations": list(args.representations), "rf_config": RF_CONFIG, "fits": fits},
        "model_checks": model_checks, "reproduction_check": repro,
        "eval_folds": list(args.eval_folds), "cube_folder": str(args.cube_folder),
        "cubes_skipped_excluded": skipped, "split_cubes_missing_on_disk": missing,
        "driver_versions": {"python": sys.version.split()[0], "numpy": np.__version__, "pandas": pd.__version__,
                            "sklearn": sklearn.__version__, "joblib": joblib.__version__},
    }
    if args.mode == "points":
        run_points(args, out_dir, handoff, models, table, split_rows, src_cols, src_wl, canon, cubes, meta)
    else:
        run_map(args, out_dir, handoff, models, table, split_rows, src_cols, src_wl, canon, cubes, meta)
    meta["finished"] = datetime.now().isoformat(timespec="seconds")
    meta["minutes"] = round((time.time() - t_start) / 60, 2)
    (out_dir / "run_metadata.json").write_text(json.dumps(meta, indent=1, default=str))
    if not args.keep_handoff and handoff.exists() and not any(handoff.iterdir()):
        handoff.rmdir()
    logger.info(f"done in {meta['minutes']} min -> {out_dir}")
    return out_dir


if __name__ == "__main__":
    if "--worker" in sys.argv:
        worker_main(sys.argv[sys.argv.index("--worker") + 1])
    else:
        run()
