"""MNF denoising (Phase 3, Task 2, v01): forward MNF, keep the first k components, inverse transform.

Import-time dependency: numpy only (same rule as mnf.py / preprocessing.py). Wraps common/mnf.py, which is not edited.

With the fitted all-component MNF (components C, rows = components, mean m) and noise covariance N:
    Z = (X - m) C^T                                       (mnf.MNF.transform)
    C N C^T = I  (unit noise variance per component)  =>  (C^T)^-1 = C N
so the exact inverse is X = m + Z (C N), and the rank-k denoised spectra are
    X_k = m + Z[:, :k] (C N)[:k]
No matrix inversion is needed; the identity is checked after fit (inverse_check_max_abs).
"""
import numpy as np

from common import mnf

DENOISE_VERSION = "v01"


class MNFDenoiser:
    """Fit an all-component MNF on X (e.g. a fit's balanced training rows) and reconstruct with k components."""

    def __init__(self, noise_cov):
        self.noise_cov = np.asarray(noise_cov, dtype=np.float64)

    def fit(self, X):
        self.mnf_ = mnf.MNF(self.noise_cov, n_components=None).fit(X)
        C = self.mnf_.components_
        N = (self.noise_cov + self.noise_cov.T) / 2
        self.inverse_ = C @ N                                  # rows: back-projection of each component
        self.eigenvalues_ = self.mnf_.eigenvalues_
        self.mean_ = self.mnf_.mean_
        self.inverse_check_max_abs = float(np.abs(self.inverse_ @ C.T - np.eye(len(C))).max())
        return self

    def transform(self, X, k):
        k = int(k)
        if not 1 <= k <= self.mnf_.n_components_:
            raise ValueError(f"k={k} outside 1..{self.mnf_.n_components_}")
        Z = self.mnf_.transform(X)
        return self.mean_ + Z[:, :k] @ self.inverse_[:k]

    def n_snr_positive(self):
        """Number of components with lambda > 1 (SNR = lambda - 1 > 0)."""
        return int((self.eigenvalues_ > 1).sum())
