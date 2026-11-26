"""Spectral sensor simulation for Phase 2d (supervisor item g, control_16; v01).

A simulated sensor is a FIXED linear operator W (n_target_bands, 369) on the canonical bands (common/preprocessing order):
    X_sensor = X_canonical @ W.T
It is not fitted: W is computed once by Pipeline_continuity_tests/Phase2/srf_weights_v01.py from the published
spectral response functions (SRFs) and persisted in common/srf_<sensor>_v01.npz (+ .json provenance). The same
SRFResample object is used in training (build_representation) and inside the saved Pipeline (prediction), so both
paths apply the identical matrix product.

Weighting rule (decided, Phase 2d): row i of W = the target band's SRF evaluated at the 369 AVIRIS-NG canonical band
centres, divided by its sum (rows sum to 1).
  - S2 MSI: the ESA 1-nm SRF table, linearly interpolated at the centres.
  - EnMAP: Gaussian SRF from centre wavelength + FWHM (sigma = FWHM / (2 sqrt(2 ln 2))).
Limitations (stated in the metadata): AVIRIS-NG's own band response (FWHM ~5.8 nm) is not deconvolved, so a simulated
band is the target SRF convolved with the AVIRIS-NG response; target-SRF parts that fall in the dropped canonical
windows (1350-1424, 1800-1979 nm) or outside 412-2501 nm get no weight (coverage reported per band); no SNR, PSF/MTF,
smile or spatial simulation.

Pipeline layout (same step names as common/feature_pipeline_v01.make_pipeline):
    Pipeline([('ds', SRFResample), ('features', ...), ('select', ColumnSelect | 'passthrough'), ('rf', RF)])
"""
import hashlib
from pathlib import Path

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

SS_VERSION = "v01"
_trapz = getattr(np, "trapezoid", None) or np.trapz   # numpy 2.x name, 1.x fallback
FWHM_TO_SIGMA = 1.0 / (2.0 * np.sqrt(2.0 * np.log(2.0)))   # 1 / 2.35482


# ── Operator ───────────────────────────────────────────────────────────────────────────────────
class SRFResample(TransformerMixin, BaseEstimator):
    """Fixed linear spectral resampling X @ weights.T (no fitted state; fit only records n_features_in_).

    weights     : (n_out, n_in) array, rows sum to 1
    names       : output band names (e.g. 'S2A_B2', 'EnMAP_418.2')
    wavelengths : output band reference wavelengths in nm (informational)
    """

    def __init__(self, weights=None, names=None, wavelengths=None):
        self.weights = weights
        self.names = names
        self.wavelengths = wavelengths

    def fit(self, X, y=None):
        X = np.asarray(X)
        W = np.asarray(self.weights)
        if X.shape[1] != W.shape[1]:
            raise ValueError(f"X has {X.shape[1]} bands, operator expects {W.shape[1]}")
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        X = np.asarray(X)
        W = np.asarray(self.weights)
        if X.shape[1] != W.shape[1]:
            raise ValueError(f"X has {X.shape[1]} bands, operator expects {W.shape[1]}")
        return X @ W.T

    def get_feature_names_out(self, input_features=None):
        return np.array(self.names, dtype=object)


def file_md5(path):
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def load_operator(npz_path, canonical_wavelengths, subset=None):
    """SRFResample from a persisted npz; asserts the npz was built for these canonical bands.

    subset : list of band names to keep (e.g. the S2 10-m bands), in that order; None = all bands in the file.
    Returns (operator, info) with info = {'file', 'md5', 'names', 'wavelengths'}.
    """
    z = np.load(npz_path, allow_pickle=False)
    if not np.array_equal(z["canonical_wavelengths"], np.asarray(canonical_wavelengths, dtype=float)):
        raise ValueError(f"{npz_path}: weights were built for other canonical bands")
    names = [str(n) for n in z["names"]]
    W, wl = z["weights"], z["wavelengths"]
    if subset is not None:
        idx = [names.index(n) for n in subset]
        W, wl, names = W[idx], wl[idx], [names[i] for i in idx]
    op = SRFResample(np.ascontiguousarray(W, dtype=np.float64), names, np.asarray(wl, dtype=float))
    op.fit(np.zeros((1, W.shape[1])))
    return op, {"file": str(npz_path), "md5": file_md5(npz_path), "names": names, "wavelengths": [float(v) for v in wl]}


def noise_for_operator(noise_cov, weights):
    """Noise covariance after a linear spectral operator: W N W^T (MNF on simulated bands)."""
    W = np.asarray(weights, dtype=np.float64)
    return W @ np.asarray(noise_cov, dtype=np.float64) @ W.T


def make_pipeline(rf, spectral, features=None, select_idx=None, select_names=None):
    """One-.predict() Pipeline from FITTED pieces (no refit); spectral = a fitted SRFResample (or any transformer)."""
    from sklearn.pipeline import Pipeline
    from common.feature_pipeline_v01 import ColumnSelect
    return Pipeline([("ds", spectral),
                     ("features", features if features is not None else "passthrough"),
                     ("select", ColumnSelect(list(map(int, select_idx)), select_names)
                      if select_idx is not None else "passthrough"),
                     ("rf", rf)])


# ── Weight construction (used by srf_weights_v01.py) ──────────────────────────────────────────────
def gaussian_srf(centre_nm, fwhm_nm, wl_nm):
    s = fwhm_nm * FWHM_TO_SIGMA
    return np.exp(-0.5 * ((np.asarray(wl_nm, float) - centre_nm) / s) ** 2)


def weights_from_response(response_at_centres):
    """Normalise one SRF sampled at the canonical centres to sum 1 (negative table values set to 0)."""
    r = np.clip(np.asarray(response_at_centres, float), 0.0, None)
    tot = r.sum()
    return r / tot if tot > 0 else r


def covered_mask(wl_nm, canonical_wavelengths):
    """True where wavelength wl lies within half a regular band spacing of a canonical band centre."""
    c = np.asarray(canonical_wavelengths, float)
    d = np.diff(c)
    half = 0.5 * d[d < 2.0 * np.median(d)].max()
    pos = np.searchsorted(c, wl_nm)
    lo = np.abs(np.asarray(wl_nm) - c[np.clip(pos - 1, 0, len(c) - 1)])
    hi = np.abs(np.asarray(wl_nm) - c[np.clip(pos, 0, len(c) - 1)])
    return np.minimum(lo, hi) <= half


def coverage_fraction(srf_fine, wl_fine, canonical_wavelengths):
    """Share of the SRF area (fine grid) that lies inside canonical coverage."""
    srf_fine = np.clip(np.asarray(srf_fine, float), 0.0, None)
    tot = _trapz(srf_fine, wl_fine)
    return float(_trapz(srf_fine * covered_mask(wl_fine, canonical_wavelengths), wl_fine) / tot) if tot > 0 else 0.0
