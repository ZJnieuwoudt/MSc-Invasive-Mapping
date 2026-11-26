"""Tests for the Phase 2d SRF operators (common/spectral_sensor_v01.py; srf_s2_v01.npz, srf_enmap_v02.npz).
    python -I test_srf_v01.py          (base_geo: needs openpyxl for the independent S2 check)

1. Weights: finite, >= 0, rows sum to 1; npz canonical wavelengths == canonical_bands_v03; constant spectrum unchanged.
2. Independent check: W @ x vs integral( SRF(l) * x(l) dl ) / integral( SRF(l) dl ) on a 0.1-nm grid, x linearly
   interpolated between canonical centres, integration restricted to canonical coverage (the operator's own
   assumption). Not exact by construction (sum of samples vs integral); max |difference| reported, must be < 1e-3 reflectance.
3. SRFResample: transform == X @ W.T exactly; joblib round-trip exact; clone() works; load_operator subset (S2 10 m).
4. S2A - S2B simulated reflectance on the ok rows of table v05 (split v02 rows), per band (descriptive).
"""
import hashlib
import io
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO))
from common import preprocessing as pp  # noqa: E402
from common import spectral_sensor_v01 as ss  # noqa: E402
from common import config as C  # noqa: E402

S2_NPZ = REPO / "common" / "srf_s2_v01.npz"
EN_NPZ = REPO / "common" / "srf_enmap_v02.npz"
S2_XLSX = C.path("srf_sources_dir") / "s2_esa" / "COPE-GSEG-EOPG-TN-15-0007 - Sentinel-2 Spectral Response Functions 2024 - 4.0.xlsx"
SPLIT_PATH = C.path("splits_dir") / "split_metadata_v02.json"
RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append(bool(ok))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


def load_X():
    sm = json.loads(SPLIT_PATH.read_text())
    tp = C.path("tables_dir") / Path(sm["table"].replace("\\", "/")).name
    assert hashlib.md5(tp.read_bytes()).hexdigest() == sm["table_md5"]
    df = pd.read_csv(tp, low_memory=False)
    src = [c for c in df.columns if c.replace(".", "", 1).isdigit()]
    rows = pd.DataFrame(sm["rows"])
    tab = df.set_index("row_id").loc[rows.row_id]
    X, st, _ = pp.preprocess_spectra(tab[src].values, np.array([float(c) for c in src]), pp.load_canonical_wavelengths())
    assert (st == pp.STATUS_OK).all()
    return X


def integral_resample(srf_fn, x, canon, lo, hi):
    fine = np.arange(lo, hi, 0.1)
    srf = np.clip(srf_fn(fine), 0, None) * ss.covered_mask(fine, canon)
    xi = np.interp(fine, canon, x)
    return np.trapz(srf * xi, fine) / np.trapz(srf, fine)


def main():
    canon = pp.load_canonical_wavelengths()
    X = load_X()
    print(f"table rows (split v02, ok): {X.shape}")
    rng = np.random.RandomState(pp.SEED)
    sample = X[rng.choice(len(X), 50, replace=False)]

    ops = {}
    for tag, path in [("S2A", S2_NPZ), ("EnMAP", EN_NPZ)]:
        z = np.load(path)
        W = z["weights"]
        check(f"{tag}: canonical wavelengths == canonical_bands_v03", np.array_equal(z["canonical_wavelengths"], canon))
        check(f"{tag}: weights finite, >= 0", np.isfinite(W).all() and (W >= 0).all(), f"shape {W.shape}")
        check(f"{tag}: rows sum to 1", np.abs(W.sum(1) - 1).max() < 1e-12, f"max |sum-1| {np.abs(W.sum(1) - 1).max():.1e}")
        op, info = ss.load_operator(path, canon)
        ops[tag] = (op, z)
        c = np.full((3, len(canon)), 0.237)
        check(f"{tag}: constant spectrum unchanged", np.abs(op.transform(c) - 0.237).max() < 1e-12)
        check(f"{tag}: transform == X @ W.T exactly", np.array_equal(op.transform(X), X @ W.T))
        buf = io.BytesIO()
        joblib.dump(op, buf)
        buf.seek(0)
        op2 = joblib.load(buf)
        check(f"{tag}: joblib round-trip exact", np.array_equal(op2.transform(X), op.transform(X)))
        cl = clone(op)
        check(f"{tag}: clone() keeps weights", np.array_equal(np.asarray(cl.weights), W) and cl.names == op.names)

    # 2. independent integration
    xl = pd.read_excel(S2_XLSX, sheet_name="Spectral Responses (S2A)")
    wl_t = xl["SR_WL"].to_numpy(float)
    s2op, s2z = ops["S2A"]
    sim = s2op.transform(sample)
    dev = []
    for k, name in enumerate(s2op.names):
        r = xl[f"S2A_SR_AV_{name.split('_')[1]}"].to_numpy(float)
        ref = np.array([integral_resample(lambda f: np.interp(f, wl_t, r), x, canon, wl_t[0], wl_t[-1]) for x in sample])
        dev.append(np.abs(sim[:, k] - ref).max())
    print("  S2A max |W x - integral| per band: " + ", ".join(f"{n.split('_')[1]} {d:.1e}" for n, d in zip(s2op.names, dev)))
    check("S2A: operator vs independent 0.1-nm integration < 1e-3", max(dev) < 1e-3, f"max {max(dev):.2e}")
    enop, enz = ops["EnMAP"]
    sim = enop.transform(sample)
    dev = []
    for k, (c, fw) in enumerate(zip(enz["wavelengths"], enz["fwhm"])):
        ref = np.array([integral_resample(lambda f: ss.gaussian_srf(c, fw, f), x, canon, c - 5 * fw, c + 5 * fw) for x in sample])
        dev.append(np.abs(sim[:, k] - ref).max())
    dev = np.array(dev)
    worst = np.argsort(dev)[::-1][:3]
    print("  EnMAP max |W x - integral|: median %.1e, worst %s" % (np.median(dev), ", ".join(f"{enop.names[i]} {dev[i]:.1e}" for i in worst)))
    check("EnMAP: operator vs independent 0.1-nm integration < 1e-3", dev.max() < 1e-3, f"max {dev.max():.2e}")

    # 3. subset
    sub = ["S2A_B2", "S2A_B3", "S2A_B4", "S2A_B8"]
    op10, _ = ss.load_operator(S2_NPZ, canon, subset=sub)
    full = s2op.transform(X)
    check("S2A 10-m subset == columns B2 B3 B4 B8 of the full operator",
          np.array_equal(op10.transform(X), full[:, [s2op.names.index(n) for n in sub]]))

    # 4. S2A - S2B
    WB = s2z["weights_s2b"]
    d = full - X @ WB.T
    print("\n  S2A - S2B simulated reflectance, table rows (n=%d):" % len(X))
    print("  band   median|d|    p99|d|    max|d|   median rel |d|/S2A")
    for k, n in enumerate(s2op.names):
        a = np.abs(d[:, k])
        print(f"  {n.split('_')[1]:5} {np.median(a):10.5f} {np.percentile(a, 99):9.5f} {a.max():9.5f}   "
              f"{np.median(a / np.abs(full[:, k])):.4f}")
    print(f"\n{sum(RESULTS)}/{len(RESULTS)} PASS")
    if not all(RESULTS):
        sys.exit(1)


if __name__ == "__main__":
    main()
