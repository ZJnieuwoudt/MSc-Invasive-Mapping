"""Phase 2b step 1: pooled MNF noise covariance from shift differences of neighbouring cube pixels.
Label-free. Run in base_geo:
    python mnf_noise_v01.py --limit 5     pilot: first 5 cubes, outputs suffixed _pilot5 (timing check)
    python mnf_noise_v01.py               full pass: writes common/mnf_noise_v01.npz/.json + per-cube CSV

Cubes: every cube file with >= 1 status-ok row in training_table_v05 (all folds incl. the holdout; user
decision). EXCLUDED_CUBES are never used (asserted). Sorted by file name; one RNG stream, RandomState(SEED).
Per cube, tiles = non-overlapping 256x256 windows on the storage-chunk grid (edge tiles clipped), drawn in
the order of one rng.permutation of the cube's tile grid; at most MAX_DRAWS candidates, target N_TILES:
  1. screen: one band (one chunk) -> fraction of non-void pixels; reject if < MIN_VALID_FRAC
  2. full read (all bands, as stored) -> common.preprocessing.preprocess_spectra on the whole tile
     (canonical 369 bands, float64); ok mask = status 'ok' (void / partial_nodata / high_rule / neg_rule
     excluded); reject if ok fraction < MIN_VALID_FRAC
  3. homogeneous windows: non-overlapping 5x5 blocks whose 25 pixels are all ok; heterogeneity = MEDIAN over
     bands of (within-block SD / |within-block mean|); keep the HOMOG_FRAC least heterogeneous blocks
  4. pairs: horizontal + vertical neighbours inside kept blocks (never across a masked pixel or a block
     edge); exact-duplicate pairs (all bands equal; orthorectification resampling) dropped
  5. reject if pairs < MIN_PAIRS
Per cube: noise covariance = cov(d)/2 over its accepted tiles' pairs (as spectral.noise_from_diffs).
Pooled noise covariance = mean of the per-cube covariances (cubes weighted equally).
Sensitivity (diagonal only, not used): HOMOG_FRAC 0.1 / 0.2 / 0.5 / 1.0 and horizontal- vs vertical-only.
Flags (reported, nothing dropped): fewer than N_TILES accepted tiles; region median noise SD above
median + 3.5 * 1.4826 * MAD across cubes (VNIR < 1000 nm, SWIR1 1000-1800 nm, SWIR2 > 1950 nm).
"""
import argparse
import hashlib
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO))
from common import mnf  # noqa: E402
from common import preprocessing as pp  # noqa: E402
from common import config as C  # noqa: E402

TABLE = C.path("tables_dir") / "training_table_v05_20261118.csv"
CUBE_FOLDER = C.path("cubes_dir")
OUT_NPZ = REPO / "common" / "mnf_noise_v01.npz"
OUT_JSON = REPO / "common" / "mnf_noise_v01.json"
TEST_TILE = C.path("work_dir") / "cache" / "mnf_test_tile_v01.npz"
CHECKPOINT_DIR = C.path("work_dir") / "mnf_noise_ckpt"

TILE = 256
N_TILES = 8
MAX_DRAWS = 24
MIN_VALID_FRAC = 0.5
BLOCK = 5
HOMOG_FRAC = 0.2
SENS_FRACS = (0.1, 0.2, 0.5, 1.0)
MIN_PAIRS = 2000
SCREEN_WL_NM = 860.0
REGIONS = {"VNIR": (0, 1000), "SWIR1": (1000, 1800), "SWIR2": (1950, 3000)}
FLAG_K = 3.5


def md5(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def tile_pairs(X, ok, h, w):
    """Blocks, heterogeneity and pair difference vectors for one tile. X: (h*w, b) float64, ok: (h*w,)."""
    hb, wb = h // BLOCK, w // BLOCK
    nb = X.shape[1]
    Xi = X.reshape(h, w, nb)[:hb * BLOCK, :wb * BLOCK].reshape(hb, BLOCK, wb, BLOCK, nb).transpose(0, 2, 1, 3, 4)
    Oi = ok.reshape(h, w)[:hb * BLOCK, :wb * BLOCK].reshape(hb, BLOCK, wb, BLOCK).transpose(0, 2, 1, 3)
    Xb = Xi.reshape(-1, BLOCK, BLOCK, nb)[Oi.reshape(-1, BLOCK * BLOCK).all(axis=1)]
    if len(Xb) == 0:
        return {}, 0
    het = np.median(Xb.std(axis=(1, 2)) / np.abs(Xb.mean(axis=(1, 2))), axis=1)
    order = np.argsort(het, kind="stable")
    out = {}
    for frac in SENS_FRACS:
        k = int(np.ceil(frac * len(Xb)))
        B = Xb[order[:k]]
        for dname, d in (("h", (B[:, :, :-1] - B[:, :, 1:]).reshape(-1, nb)),
                         ("v", (B[:, :-1, :] - B[:, 1:, :]).reshape(-1, nb))):
            dup = (d == 0).all(axis=1)
            out[(frac, dname)] = (d[~dup], int(dup.sum()))
    return out, len(Xb)


def process_cube(cube_path, rng, canonical, test_state):
    t0 = time.time()
    import h5py
    g = pp.cube_grid(cube_path)
    wl = g["wavelengths"]
    sel = pp.select_bands(wl, canonical)
    screen_band = int(sel[np.argmin(np.abs(canonical - SCREEN_WL_NM))])
    _, ny, nx = g["shape"]
    nty, ntx = -(-ny // TILE), -(-nx // TILE)
    order = rng.permutation(nty * ntx)
    nb = len(canonical)
    acc = {key: [np.zeros(nb), np.zeros(nb), 0, 0] for key in [(f, d) for f in SENS_FRACS for d in ("h", "v")]}
    S1, S2, n_main, dup_main = np.zeros(nb), np.zeros((nb, nb)), 0, 0
    tiles, reasons = [], {"screen_valid<0.5": 0, "ok_frac<0.5": 0, f"pairs<{MIN_PAIRS}": 0}
    n_drawn = 0
    with h5py.File(cube_path, "r") as f:
        ds = f["reflectance/reflectance"]
        for t in order[:MAX_DRAWS]:
            if len(tiles) >= N_TILES:
                break
            n_drawn += 1
            ty, tx = divmod(int(t), ntx)
            r0, c0 = ty * TILE, tx * TILE
            r1, c1 = min(r0 + TILE, ny), min(c0 + TILE, nx)
            h, w = r1 - r0, c1 - c0
            band = ds[screen_band, r0:r1, c0:c1]
            if (band != pp.VOID_VALUE).mean() < MIN_VALID_FRAC:
                reasons["screen_valid<0.5"] += 1
                continue
            raw = ds[:, r0:r1, c0:c1]
            rows = pp.cube_to_rows(raw)
            X, status, _ = pp.preprocess_spectra(rows, wl, canonical)
            ok = status == pp.STATUS_OK
            if ok.mean() < MIN_VALID_FRAC:
                reasons["ok_frac<0.5"] += 1
                continue
            pairs, n_ok_blocks = tile_pairs(X, ok, h, w)
            n_pairs = sum(len(pairs[(HOMOG_FRAC, d)][0]) for d in ("h", "v")) if pairs else 0
            if n_pairs < MIN_PAIRS:
                reasons[f"pairs<{MIN_PAIRS}"] += 1
                continue
            if not test_state.get("per_pixel_checked"):
                # amendment 3: one call per tile == one call per pixel (asserted on this tile)
                t1 = time.time()
                for i in range(len(rows)):
                    xi, si, _ = pp.preprocess_spectra(rows[i:i + 1], wl, canonical)
                    assert si[0] == status[i] and np.array_equal(xi[0], X[i], equal_nan=True), f"pixel {i} differs"
                test_state["per_pixel_checked"] = f"{cube_path.name} tile ({r0},{c0}) {h}x{w}: {len(rows)} pixels identical ({time.time() - t1:.0f} s)"
                print(f"    per-tile vs per-pixel preprocess_spectra: {test_state['per_pixel_checked']}")
            if not test_state.get("test_tile") and not TEST_TILE.exists() and h >= 32 and w >= 32:
                img = X.reshape(h, w, nb)[:32, :32]
                if ok.reshape(h, w)[:32, :32].all():
                    TEST_TILE.parent.mkdir(exist_ok=True)
                    np.savez_compressed(TEST_TILE, img=img.astype(np.float32), wavelengths=canonical,
                                        source=f"{cube_path.name} rows {r0}:{r0 + 32} cols {c0}:{c0 + 32}")
                    test_state["test_tile"] = str(TEST_TILE.name)
            for key, (d, ndup) in pairs.items():
                a = acc[key]
                a[0] += d.sum(axis=0)
                a[1] += (d * d).sum(axis=0)
                a[2] += len(d)
                a[3] += ndup
            for dname in ("h", "v"):
                d, ndup = pairs[(HOMOG_FRAC, dname)]
                S1 += d.sum(axis=0)
                S2 += d.T @ d
                n_main += len(d)
                dup_main += ndup
            tiles.append(dict(r0=r0, c0=c0, h=h, w=w, ok_frac=round(float(ok.mean()), 4), ok_blocks=n_ok_blocks, pairs=n_pairs))
    res = dict(cube_file=cube_path.name, scid=cube_path.stem.split("_L2A")[0], shape=f"{ny}x{nx}",
               tiles_drawn=n_drawn, tiles_accepted=len(tiles), **{f"rej_{k}": v for k, v in reasons.items()},
               pairs=n_main, duplicate_pairs_dropped=dup_main, seconds=round(time.time() - t0, 1), tiles=tiles)
    cov = mnf.noise_cov_from_sums(S1, S2, n_main) if n_main > 1 else None
    sens = {}
    for (frac, dname), (s1, s2, n, ndup) in acc.items():
        if n > 1:
            sens[(frac, dname)] = ((s2 - s1 ** 2 / n) / (n - 1) / 2.0, n)
    return res, cov, sens


def region_medians(sd, wl):
    return {r: float(np.median(sd[(wl >= lo) & (wl < hi)])) for r, (lo, hi) in REGIONS.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    tag = f"_pilot{a.limit}" if a.limit else ""
    out_csv = C.path("work_dir") / f"mnf_noise_per_cube_v01{tag}.csv"
    out_png = C.path("work_dir") / f"mnf_noise_v01{tag}_per_cube.png"
    out_png2 = C.path("work_dir") / f"mnf_noise_v01{tag}_pooled_sd.png"
    out_npz = OUT_NPZ.with_name(OUT_NPZ.stem + tag + ".npz") if tag else OUT_NPZ
    out_json = OUT_JSON.with_name(OUT_JSON.stem + tag + ".json") if tag else OUT_JSON
    if tag:   # pilot outputs live next to this script, not in common/
        out_npz, out_json = C.path("work_dir") / out_npz.name, C.path("work_dir") / out_json.name
    for p in (out_csv, out_png, out_png2, out_npz, out_json):
        if p.exists():
            raise FileExistsError(f"{p} exists; bump the version instead of overwriting")

    canonical = pp.load_canonical_wavelengths()
    t = pd.read_csv(TABLE, usecols=["cube_file", "status"], low_memory=False)
    used = sorted(t.cube_file[t.status == pp.STATUS_OK].unique())
    assert not any(pp.excluded_cube_reason(c) for c in used), "an EXCLUDED_CUBES entry has ok rows"
    on_disk = sorted(p.name for p in CUBE_FOLDER.glob("*.nc"))
    skipped = {}
    for c in on_disk:
        if c not in used:
            r = pp.excluded_cube_reason(c)
            skipped[c] = f"EXCLUDED_CUBES: {r}" if r else "no status-ok row in training_table_v05"
    assert set(used) <= set(on_disk)
    print(f"cubes on disk {len(on_disk)}; used {len(used)} (>= 1 ok row in {TABLE.name}); skipped {len(skipped)}:")
    for c, r in skipped.items():
        print(f"  skip {c}: {r[:110]}")
    todo = used[:a.limit] if a.limit else used

    rng = np.random.RandomState(pp.SEED)
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    rows, covs, sens_all, test_state = [], {}, {}, {}
    t_start = time.time()
    for k, c in enumerate(todo, 1):
        res, cov, sens = process_cube(CUBE_FOLDER / c, rng, canonical, test_state)
        rows.append(res)
        if cov is not None:
            covs[c] = cov
        sens_all[c] = sens
        el = time.time() - t_start
        print(f"[{k}/{len(todo)}] {c[:34]} {res['shape']:>10} tiles {res['tiles_accepted']}/{res['tiles_drawn']} "
              f"pairs {res['pairs']:6d} dup {res['duplicate_pairs_dropped']:4d} {res['seconds']:5.1f}s "
              f"(elapsed {el / 60:.1f} min, ETA {el / k * (len(todo) - k) / 60:.1f} min)", flush=True)
    total = time.time() - t_start
    print(f"\ntime: {total / 60:.2f} min for {len(todo)} cubes = {total / len(todo):.1f} s/cube; "
          f"estimate for all {len(used)} cubes: {total / len(todo) * len(used) / 60:.0f} min")

    # per-cube table
    df = pd.DataFrame([{k: v for k, v in r.items() if k != "tiles"} for r in rows])
    sd = {c: np.sqrt(np.diag(cv)) for c, cv in covs.items()}
    for reg in REGIONS:
        df[f"noise_sd_median_{reg}"] = [region_medians(sd[c], canonical)[reg] if c in sd else np.nan for c in df.cube_file]
    flags = []
    thresholds = {}
    for reg in REGIONS:
        v = df[f"noise_sd_median_{reg}"]
        med, mad = np.nanmedian(v), np.nanmedian(np.abs(v - np.nanmedian(v))) * 1.4826
        thresholds[reg] = float(med + FLAG_K * mad)
    for _, r in df.iterrows():
        f = []
        if r.tiles_accepted < N_TILES:
            f.append(f"few_tiles({r.tiles_accepted})")
        for reg in REGIONS:
            if r[f"noise_sd_median_{reg}"] > thresholds[reg]:
                f.append(f"noisy_{reg}")
        flags.append(";".join(f))
    df["flag"] = flags
    band_cols = pd.DataFrame([sd[c] if c in sd else np.full(len(canonical), np.nan) for c in df.cube_file],
                             columns=[f"sd_{pp.band_label(w)}" for w in canonical])
    pd.concat([df, band_cols], axis=1).to_csv(out_csv, index=False, float_format="%.6g")

    # pooled
    pooled = np.mean([covs[c] for c in df.cube_file if c in covs], axis=0)
    ev = np.linalg.eigvalsh(pooled)
    psd = np.sqrt(np.diag(pooled))
    print(f"\npooled noise covariance: {len(covs)} cubes, {int(df.pairs.sum())} pairs; smallest eigenvalue {ev.min():.3g}, "
          f"largest {ev.max():.3g}, condition number {ev.max() / ev.min():.3g}; positive definite: {bool(ev.min() > 0)}")
    print("pooled noise SD per region (median over bands):", {k: f"{v:.3g}" for k, v in region_medians(psd, canonical).items()})

    print("\nsensitivity (pooled noise SD, median over bands of each region; diagonal only):")
    sens_rows = []
    for frac in SENS_FRACS:
        for dset in (("h", "v"), ("h",), ("v",)):
            var = np.mean([sum(sens_all[c][(frac, d)][0] * sens_all[c][(frac, d)][1] for d in dset if (frac, d) in sens_all[c])
                           / sum(sens_all[c][(frac, d)][1] for d in dset if (frac, d) in sens_all[c])
                           for c in covs], axis=0)
            rm = region_medians(np.sqrt(var), canonical)
            sens_rows.append(dict(homog_frac=frac, directions="+".join(dset), **{k: round(v, 6) for k, v in rm.items()}))
    sens_df = pd.DataFrame(sens_rows)
    print(sens_df.to_string(index=False))

    print("\nper-cube summary:")
    print(f"tiles accepted: {df.tiles_accepted.value_counts().sort_index().to_dict()}")
    print(f"rejections (tiles): " + ", ".join(f"{c[4:]}={int(df[c].sum())}" for c in df.columns if c.startswith("rej_")))
    print(f"valid pairs per cube: min {df.pairs.min()}, p5 {df.pairs.quantile(.05):.0f}, median {df.pairs.median():.0f}, "
          f"p95 {df.pairs.quantile(.95):.0f}, max {df.pairs.max()}; duplicate pairs dropped {int(df.duplicate_pairs_dropped.sum())} "
          f"({100 * df.duplicate_pairs_dropped.sum() / max(1, df.duplicate_pairs_dropped.sum() + df.pairs.sum()):.2f} %)")
    print(f"flag thresholds (median + {FLAG_K}*1.4826*MAD): " + ", ".join(f"{k} {v:.3g}" for k, v in thresholds.items()))
    fl = df[df.flag != ""]
    print(f"flagged cubes: {len(fl)}")
    if len(fl):
        print(fl[["cube_file", "tiles_accepted", "pairs"] + [f"noise_sd_median_{r}" for r in REGIONS] + ["flag"]].to_string(index=False))

    # plots
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(len(REGIONS), 1, figsize=(12, 8), sharex=True)
    for ax, reg in zip(axes, REGIONS):
        v = df[f"noise_sd_median_{reg}"].values
        ax.scatter(np.arange(len(v)), v, s=10, c=np.where(df.flag.str.contains(f"noisy_{reg}"), "tab:red", "tab:blue"))
        ax.axhline(thresholds[reg], color="tab:red", lw=0.8, ls="--", label="flag threshold")
        ax.set_ylabel(f"{reg}\nmedian noise SD")
        ax.legend(loc="upper right", fontsize=8)
    axes[-1].set_xlabel("cube (sorted by file name)")
    fig.suptitle("Per-cube noise SD (shift differences in homogeneous 5x5 blocks)")
    fig.tight_layout()
    fig.savefig(out_png, dpi=130)
    fig, ax = plt.subplots(figsize=(12, 4.5))
    gaps = np.flatnonzero(np.diff(canonical) > 20)
    wlp, sdp = np.insert(canonical, gaps + 1, np.nan), np.insert(psd, gaps + 1, np.nan)
    ax.plot(wlp, sdp, color="k", lw=1.2, label=f"pooled (homog. {HOMOG_FRAC:.0%}, h+v) - used")
    for frac in SENS_FRACS:
        if frac == HOMOG_FRAC:
            continue
        var = np.mean([(sum(sens_all[c][(frac, d)][0] * sens_all[c][(frac, d)][1] for d in "hv")
                        / sum(sens_all[c][(frac, d)][1] for d in "hv")) for c in covs], axis=0)
        ax.plot(wlp, np.insert(np.sqrt(var), gaps + 1, np.nan), lw=0.8, label=f"homog. {frac:.0%} (diag., sensitivity)")
    ax.set_yscale("log")
    ax.set_xlabel("wavelength (nm)")
    ax.set_ylabel("noise SD (reflectance)")
    ax.legend(fontsize=8)
    ax.set_title(f"Pooled noise SD per band ({len(covs)} cubes)")
    fig.tight_layout()
    fig.savefig(out_png2, dpi=130)

    np.savez(out_npz, noise_cov=pooled, wavelengths=canonical, n_cubes=len(covs), n_pairs=int(df.pairs.sum()))
    meta = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "script": "Pipeline_continuity_tests/Phase2/mnf_noise_v01.py" + (f" --limit {a.limit}" if a.limit else ""),
        "mnf_module_version": mnf.MNF_VERSION,
        "preprocessing_version": pp.PREPROCESSING_VERSION, "canonical_bands": pp.CANONICAL_BANDS_PATH.name,
        "table": C.rel(TABLE), "table_md5": md5(TABLE),
        "SEED": pp.SEED, "rng": "one numpy RandomState(SEED) stream; per cube (sorted by file name) one permutation of its tile grid",
        "parameters": {
            "tile": TILE, "tiles_per_cube_target": N_TILES, "max_candidate_draws_per_cube": MAX_DRAWS,
            "min_valid_fraction": MIN_VALID_FRAC, "screen": f"one band ({SCREEN_WL_NM} nm canonical band), fraction not -9999",
            "valid_pixels": "preprocess_spectra status == 'ok' (one call per tile; per-pixel equality asserted on one tile)",
            "block": f"{BLOCK}x{BLOCK} non-overlapping, all 25 pixels ok",
            "heterogeneity": "MEDIAN over bands of (within-block SD / |within-block mean|)",
            "homogeneous_fraction_kept": HOMOG_FRAC, "pairs": "horizontal + vertical neighbours inside kept blocks; exact duplicates dropped",
            "min_pairs_per_tile": MIN_PAIRS, "min_pairs_reason": "per-tile per-band noise SD to about +-1.6 % (1/sqrt(2*2000))",
            "estimator": "per cube cov(d)/2 (ddof=1), as spectral.noise_from_diffs; pooled = mean of per-cube covariances (equal weight)",
            "flag_rule": f"tiles_accepted < {N_TILES}; region median noise SD > median + {FLAG_K}*1.4826*MAD across cubes",
            "regions_nm": REGIONS,
        },
        "per_pixel_check": test_state.get("per_pixel_checked"),
        "cubes_used": [{"cube_file": r["cube_file"], "tiles_accepted": r["tiles_accepted"], "pairs": r["pairs"],
                        "flag": f, "tiles": r["tiles"]} for r, f in zip(rows, df.flag)],
        "cubes_skipped": skipped if not a.limit else {**skipped, **{c: "not in pilot" for c in used[a.limit:]}},
        "n_cubes_used": len(covs), "n_pairs": int(df.pairs.sum()),
        "pooled": {"smallest_eigenvalue": float(ev.min()), "largest_eigenvalue": float(ev.max()),
                   "condition_number": float(ev.max() / ev.min())},
        "flag_thresholds": thresholds,
        "sensitivity_region_median_sd": sens_rows,
        "seconds": round(total, 1),
    }
    out_json.write_text(json.dumps(meta, indent=1))
    print(f"\nwrote {out_npz.name}, {out_json.name}, {out_csv.name}, {out_png.name}, {out_png2.name}")


if __name__ == "__main__":
    main()
