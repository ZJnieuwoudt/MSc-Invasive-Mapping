"""Map mode on all usable cubes, resumable (Phase 3). Uses classify_hypercube_v_1_1_1 unchanged (imported).

Run in BioScape_SK_202511:
    python run_map_all_v01.py [--cube-folder DIR] [--root DIR] [--cubes scid ...] [--reserve-gb 5]

- Final-fit models, 9 representations x {native, 10, 20, 30, 60 m}; no vegetation mask.
- Resumable: each finished cube gets <root>/cubes/<scid>/DONE.json, written only after all 50 rasters
  (9 x 5 classified + 4 valid-fraction + 1 status) exist. A restart skips DONE cubes; a cube folder without DONE
  (interrupted) is deleted and redone. Leftover handoff folders are deleted too.
- Disk: before each cube, the handoff size is estimated from the cube's grid (native float32 369 bands + float64
  coarse grids) x 1.25 + --reserve-gb; if free space on the output drive is lower, the run stops cleanly (exit 3).
- A PARITY GATE failure stops the whole run (exit 2). Any other error marks the cube FAILED (FAILED.txt with the
  traceback) and the run continues; failed cubes are retried on the next start.
- Progress / timing per cube in <root>/run_log.txt (appended across sessions); session metadata in
  <root>/sessions/<stamp>.json; summary (map_summary_v01) written at the end of every session.
"""
import argparse
import json
import shutil
import subprocess
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import classify_hypercube_v_1_1_1 as ch      # noqa: E402
from classify_hypercube_v_1_1_1 import logger, pp, md5   # noqa: E402

DEFAULT_ROOT = ch.OUTPUT_BASE / "map_full"
N_RASTERS_EXPECTED = len(ch.REPRESENTATIONS) * (1 + len(ch.RESOLUTIONS_M)) + len(ch.RESOLUTIONS_M) + 1   # 50

DIMS_CODE = r"""
import h5py, json, sys, glob, os, numpy as np
out = {}
for f in sorted(glob.glob(os.path.join(sys.argv[1], '*.nc'))):
    with h5py.File(f, 'r') as h:
        e = h['easting'][:]; n = h['northing'][:]
        out[os.path.basename(f)[:22]] = [int(len(n)), int(len(e)), float(abs(e[1] - e[0])), float(abs(n[1] - n[0]))]
print(json.dumps(out))
"""


def cube_dims(folder):
    r = subprocess.run([str(ch.BASE_GEO_PYTHON), "-c", DIMS_CODE, str(folder)], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"cube dims failed: {r.stderr[-500:]}")
    return json.loads(r.stdout.strip().splitlines()[-1])


def handoff_bytes(ny, nx, dx, dy):
    b = ny * nx * 369 * 4 + ny * nx                                        # native X float32 + status
    for t in ch.RESOLUTIONS_M:
        cells = int(np.ceil(ny * dy / t) + 1) * int(np.ceil(nx * dx / t) + 1) if max(dx, dy) < t else ny * nx
        b += cells * (369 * 8 + 16)                                        # X float64 + frac + nonvoid
    return int(b * 1.25)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cube-folder", type=Path, default=ch.CUBE_FOLDER)
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    ap.add_argument("--cubes", nargs="*", default=None)
    ap.add_argument("--reserve-gb", type=float, default=5.0)
    a = ap.parse_args()
    root = a.root
    (root / "cubes").mkdir(parents=True, exist_ok=True)
    (root / "sessions").mkdir(exist_ok=True)
    handoff = root / "_handoff"
    if handoff.exists():
        shutil.rmtree(handoff)                       # leftovers of an interrupted session
    handoff.mkdir()
    ch.setup_logging(root)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    t_session = time.time()
    git = ch.git_state()
    logger.info(f"\n===== map session {stamp} ({ch.SCRIPT_VERSION}, runner run_map_all_v01) root {root}")
    logger.info(f"git {git['commit'][:8]} clean={git['working_tree_clean']}")

    args = ch.parse_args(["--mode", "map", "--cube-folder", str(a.cube_folder), "--out", str(root)])
    models, model_checks, rm = ch.load_models(args.representations, ch.MAP_FITS)
    table, split, split_rows, src_cols, src_wl = ch.load_table_and_split()
    canon = pp.load_canonical_wavelengths()
    repro = ch.reproduction_check(models, table, split, src_cols, src_wl, canon)
    logger.info(f"models: {len(models)} final-fit Pipelines verified; reproduction {sum(r['bit_identical'] for r in repro)}/{len(repro)}")
    all_cubes = {p.name[:22]: p for p in sorted(Path(a.cube_folder).glob("*.nc"))}
    skipped = {s: pp.excluded_cube_reason(s) for s in all_cubes if pp.excluded_cube_reason(s)}
    cubes = {s: p for s, p in all_cubes.items() if s not in skipped and (not a.cubes or s in a.cubes)}
    dims = cube_dims(a.cube_folder)
    session = {"stamp": stamp, "script": ch.SCRIPT_VERSION, "script_md5": md5(ch.__file__),
               "runner_md5": md5(__file__), "resample_md5": md5(ch.rs.__file__), "git": git,
               "model_checks": model_checks, "reproduction_check": repro, "cubes_usable": len(cubes),
               "cubes_skipped_excluded": skipped, "min_valid_fraction": args.min_valid_fraction,
               "resolutions_m": args.resolutions, "representations": args.representations, "vegetation_mask": "none",
               "done": [], "failed": [], "skipped_done": [], "stopped": None}
    logger.info(f"{len(cubes)} usable cubes ({len(skipped)} EXCLUDED_CUBES skipped)")

    exit_code = 0
    for i, (scid, path) in enumerate(cubes.items(), 1):
        cdir = root / "cubes" / scid
        if (cdir / "DONE.json").exists():
            session["skipped_done"].append(scid)
            continue
        if cdir.exists():
            shutil.rmtree(cdir)
        ny, nx, dx, dy = dims[scid]
        need = handoff_bytes(ny, nx, dx, dy) + int(a.reserve_gb * 1024 ** 3)
        free = shutil.disk_usage(root).free
        if free < need:
            msg = f"STOP: free disk {free / 1024 ** 3:.1f} GB < needed {need / 1024 ** 3:.1f} GB for {scid}"
            logger.info(msg)
            session["stopped"] = msg
            exit_code = 3
            break
        cdir.mkdir(parents=True)
        tc = time.time()
        meta_c = {}
        logger.info(f"[{i}/{len(cubes)}] {scid} ({ny} x {nx} px, {dx:.2f} m; handoff est. {need / 1024 ** 3:.1f} GB incl. reserve; "
                    f"free {free / 1024 ** 3:.0f} GB)")
        try:
            ch.run_map(args, cdir, handoff, models, table, split_rows, src_cols, src_wl, canon, {scid: path}, meta_c)
            n_tif = len([p for p in (cdir / "maps").rglob("*.tif")])
            if n_tif != N_RASTERS_EXPECTED:
                raise RuntimeError(f"{n_tif} rasters written, expected {N_RASTERS_EXPECTED}")
            done = {"scid": scid, "finished": datetime.now().isoformat(timespec="seconds"),
                    "seconds": round(time.time() - tc, 1), "n_rasters": n_tif, "session": stamp,
                    "script_md5": session["script_md5"], **meta_c}
            (cdir / "DONE.json").write_text(json.dumps(done, indent=1, default=str))
            session["done"].append(scid)
            el = time.time() - t_session
            n_done_s = len(session["done"])
            left = len(cubes) - i
            logger.info(f"  OK {scid} in {done['seconds']:.0f} s | session: {n_done_s} done, {el / 60:.1f} min, "
                        f"~{el / n_done_s * left / 3600:.1f} h left (upper bound)")
        except Exception as exc:   # noqa: BLE001
            tb = traceback.format_exc()
            hd = handoff / f"{scid}_map"
            if hd.exists():
                import gc
                gc.collect()
                shutil.rmtree(hd, ignore_errors=True)
            if "PARITY GATE FAILED" in str(exc):
                logger.info(f"  {exc}\nSTOP: parity gate failure")
                (cdir / "FAILED.txt").write_text(tb)
                session["failed"].append({"scid": scid, "error": str(exc)})
                session["stopped"] = str(exc)
                exit_code = 2
                break
            (cdir / "FAILED.txt").write_text(tb)
            session["failed"].append({"scid": scid, "error": str(exc)[:500]})
            logger.info(f"  FAILED {scid}: {exc}")

    session["minutes"] = round((time.time() - t_session) / 60, 2)
    session["finished"] = datetime.now().isoformat(timespec="seconds")
    (root / "sessions" / f"{stamp}.json").write_text(json.dumps(session, indent=1, default=str))
    logger.info(f"session {stamp}: {len(session['done'])} done, {len(session['failed'])} failed, "
                f"{len(session['skipped_done'])} already done; {session['minutes']} min; exit {exit_code}")
    import map_summary_v01
    map_summary_v01.summarise(root, len(cubes))
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
