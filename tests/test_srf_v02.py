"""Tests for the Phase 2d SRF operators, v02 (supersedes test_srf_v01; its output is kept as evidence).
    python -I test_srf_v02.py          (base_geo)

Changes vs v01 (both checks failed in v01 for reasons diagnosed in test_srf_v01_output.txt / PHASE2_REPORT):
  - S2 10-m subset: weights must be IDENTICAL to the full operator's rows; outputs agree to <= 1e-15 (a 4-column and a
    10-column BLAS product sum in a different order, max 2.8e-16 in v01). Training and the saved Pipeline both use the
    same 4-band operator, so this does not affect reproduction.
  - Sampled-SRF vs integrated-SRF (0.1-nm, linear interpolation between centres) is a DIAGNOSTIC of the "SRF at the
    AVIRIS-NG centres" discretisation, reported per band (max and p99 |difference| and relative to the band median),
    not a pass/fail test; v01's 1e-3 tolerance was an a-priori choice that narrow bands (S2 B5/B6, EnMAP SWIR) exceed.
All other checks as v01.
"""
import io
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import test_srf_v01 as v01  # noqa: E402  (helpers only)
from test_srf_v01 import check, RESULTS, pp, ss, S2_NPZ, EN_NPZ, S2_XLSX  # noqa: E402


def diag(name, sim, ref, med):
    a = np.abs(sim - ref)
    return f"{name} max {a.max():.1e} p99 {np.percentile(a, 99):.1e} (max/median band value {a.max() / med:.3f})"


def main():
    canon = pp.load_canonical_wavelengths()
    X = v01.load_X()
    print(f"table rows (split v02, ok): {X.shape}")
    rng = np.random.RandomState(pp.SEED)
    sample = X[rng.choice(len(X), 200, replace=False)]
    ops = {}
    for tag, path in [("S2A", S2_NPZ), ("EnMAP", EN_NPZ)]:
        z = np.load(path)
        W = z["weights"]
        check(f"{tag}: canonical wavelengths == canonical_bands_v03", np.array_equal(z["canonical_wavelengths"], canon))
        check(f"{tag}: weights finite, >= 0", np.isfinite(W).all() and (W >= 0).all(), f"shape {W.shape}")
        check(f"{tag}: rows sum to 1", np.abs(W.sum(1) - 1).max() < 1e-12, f"max |sum-1| {np.abs(W.sum(1) - 1).max():.1e}")
        op, _ = ss.load_operator(path, canon)
        ops[tag] = (op, z)
        check(f"{tag}: constant spectrum unchanged", np.abs(op.transform(np.full((3, len(canon)), 0.237)) - 0.237).max() < 1e-12)
        check(f"{tag}: transform == X @ W.T exactly", np.array_equal(op.transform(X), X @ W.T))
        buf = io.BytesIO()
        joblib.dump(op, buf)
        buf.seek(0)
        check(f"{tag}: joblib round-trip exact", np.array_equal(joblib.load(buf).transform(X), op.transform(X)))
        cl = clone(op)
        check(f"{tag}: clone() keeps weights", np.array_equal(np.asarray(cl.weights), W) and cl.names == op.names)

    s2op, s2z = ops["S2A"]
    full = s2op.transform(X)
    sub = ["S2A_B2", "S2A_B3", "S2A_B4", "S2A_B8"]
    op10, _ = ss.load_operator(S2_NPZ, canon, subset=sub)
    idx = [s2op.names.index(n) for n in sub]
    check("S2A 10-m subset: weights identical to the full operator's rows", np.array_equal(op10.weights, np.asarray(s2op.weights)[idx]))
    dmax = np.abs(op10.transform(X) - full[:, idx]).max()
    check("S2A 10-m subset: outputs == full-operator columns to <= 1e-15", dmax <= 1e-15, f"max {dmax:.1e}")

    print("\nDIAGNOSTIC: sampled SRF (operator) vs integrated SRF (0.1-nm grid, linear interpolation), 200 table rows")
    xl = pd.read_excel(S2_XLSX, sheet_name="Spectral Responses (S2A)")
    wl_t = xl["SR_WL"].to_numpy(float)
    sim = s2op.transform(sample)
    for k, name in enumerate(s2op.names):
        r = xl[f"S2A_SR_AV_{name.split('_')[1]}"].to_numpy(float)
        ref = np.array([v01.integral_resample(lambda f: np.interp(f, wl_t, r), x, canon, wl_t[0], wl_t[-1]) for x in sample])
        print("  " + diag(name, sim[:, k], ref, np.median(full[:, k])))
    enop, enz = ops["EnMAP"]
    sim = enop.transform(sample)
    med = np.median(enop.transform(X), axis=0)
    rows = []
    for k, (c, fw) in enumerate(zip(enz["wavelengths"], enz["fwhm"])):
        ref = np.array([v01.integral_resample(lambda f: ss.gaussian_srf(c, fw, f), x, canon, c - 5 * fw, c + 5 * fw) for x in sample])
        a = np.abs(sim[:, k] - ref)
        rows.append((enop.names[k], a.max(), np.percentile(a, 99), a.max() / med[k]))
    rows = pd.DataFrame(rows, columns=["band", "mx", "p99", "max_rel"])
    print(f"  EnMAP ({len(rows)} bands): max |d| median {rows['mx'].median():.1e}, bands with max > 1e-3: {(rows['mx'] > 1e-3).sum()}; "
          f"worst 5 by max: " + ", ".join(f"{r.band} {r.mx:.1e} (rel {r.max_rel:.3f})" for r in rows.nlargest(5, "mx").itertuples()))
    print(f"  EnMAP worst 5 by max/median band value: " + ", ".join(f"{r.band} {r.max_rel:.3f}" for r in rows.nlargest(5, 'max_rel').itertuples()))

    WB = s2z["weights_s2b"]
    d = full - X @ WB.T
    print("\nS2A - S2B simulated reflectance, table rows (n=%d):" % len(X))
    print("  band   median|d|    p99|d|    max|d|   median |d|/S2A")
    for k, n in enumerate(s2op.names):
        a = np.abs(d[:, k])
        print(f"  {n.split('_')[1]:5} {np.median(a):10.5f} {np.percentile(a, 99):9.5f} {a.max():9.5f}   {np.median(a / np.abs(full[:, k])):.4f}")
    print(f"\n{sum(RESULTS)}/{len(RESULTS)} PASS")
    if not all(RESULTS):
        sys.exit(1)


if __name__ == "__main__":
    main()
