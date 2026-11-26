"""Minimum Noise Fraction (MNF) transform and noise-estimation helpers (Phase 2b, v01).

Import-time dependency: numpy only (same rule as preprocessing.py; the module must import in base_geo,
which reads the cubes, and in BioScape_SK_202511, which fits and loads the models).

MNF (Green et al. 1988): with a noise covariance N (estimated once, label-free, from shift differences of
neighbouring cube pixels; common/mnf_noise_v01.npz) and the data covariance S of the fit's training rows,
solve S v = lambda N v. Implementation: whiten the noise (N = U diag(s) U^T, W = U diag(s)^-1/2), then
eigendecompose W^T S W = V diag(lambda) V^T, eigenvalues sorted descending. The MNF components are the
columns of W V; transform(X) = (X - mean) @ (W V)[:, :k].
  lambda = data variance / noise variance along the component (noise-whitened variance); SNR = lambda - 1.
  Components satisfy components @ N @ components^T = I (unit noise variance in every component).
Sign convention: the largest-|loading| entry of each component is positive (deterministic output).

The class follows the scikit-learn transformer interface (fit / transform / fit_transform / get_params /
set_params) without importing sklearn, and is persisted with joblib like PCA / FastICA.

Spectral downsampling: the DS×N representation averages groups of N adjacent bands (trailing bands that
do not fill a group are dropped; control notebooks' spectral_downsample_combine). That is a linear map A,
so the noise covariance of the downsampled data is A N A^T (noise_for_ds).
"""
import numpy as np

MNF_VERSION = "v01"


# ── Noise from shift differences ────────────────────────────────────────────────────────────
def shift_diffs(img, direction):
    """Difference vectors between neighbouring pixels of an (rows, cols, bands) image.

    direction: 'right' (x[r, c] - x[r, c+1]), 'lower' (x[r, c] - x[r+1, c]) or 'lowerright'
    (x[r, c] - x[r+1, c+1]); same definitions as spectral.noise_from_diffs. Returns (n_pairs, bands).
    """
    img = np.asarray(img)
    if direction == "right":
        d = img[:, :-1] - img[:, 1:]
    elif direction == "lower":
        d = img[:-1, :] - img[1:, :]
    elif direction == "lowerright":
        d = img[:-1, :-1] - img[1:, 1:]
    else:
        raise ValueError(direction)
    return d.reshape(-1, img.shape[-1])


def noise_cov_from_diffs(d):
    """Noise covariance from difference vectors: cov(d) / 2 (ddof=1), as spectral.noise_from_diffs."""
    d = np.asarray(d, dtype=np.float64)
    return np.cov(d, rowvar=False) / 2.0


def noise_cov_from_sums(s1, s2, n):
    """cov(d) / 2 from accumulated sums: s1 = sum(d), s2 = sum(d d^T), n pairs (ddof=1)."""
    mu = s1 / n
    return (s2 - n * np.outer(mu, mu)) / (n - 1) / 2.0


# ── Spectral downsampling as a linear map ──────────────────────────────────────────────────
def ds_matrix(n_bands, n_combine):
    """(n_bands // n_combine, n_bands) averaging matrix: row g = mean of bands g*n .. g*n+n-1."""
    n_out = n_bands // n_combine
    A = np.zeros((n_out, n_bands))
    for g in range(n_out):
        A[g, g * n_combine:(g + 1) * n_combine] = 1.0 / n_combine
    return A


def noise_for_ds(noise_cov, n_combine):
    """Noise covariance after DS×n_combine band averaging: A N A^T."""
    noise_cov = np.asarray(noise_cov, dtype=np.float64)
    A = ds_matrix(noise_cov.shape[0], n_combine)
    return A @ noise_cov @ A.T


# ── MNF transformer ─────────────────────────────────────────────────────────────────────────
class MNF:
    """MNF transform with a fixed (pre-estimated) noise covariance; the data covariance comes from fit(X).

    Parameters
    ----------
    noise_cov    : (n_features, n_features) noise covariance, symmetric positive definite
    n_components : int or None (None = all components)

    Attributes after fit: mean_, components_ (n_components_, n_features), eigenvalues_ (all, descending;
    lambda = variance / noise variance), n_components_, n_features_in_, noise_condition_number_.
    """

    def __init__(self, noise_cov, n_components=None):
        self.noise_cov = noise_cov
        self.n_components = n_components

    # sklearn-style parameter access (no sklearn import)
    def get_params(self, deep=True):
        return {"noise_cov": self.noise_cov, "n_components": self.n_components}

    def set_params(self, **params):
        for k, v in params.items():
            if k not in ("noise_cov", "n_components"):
                raise ValueError(f"invalid parameter {k}")
            setattr(self, k, v)
        return self

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=np.float64)
        N = np.asarray(self.noise_cov, dtype=np.float64)
        n_feat = X.shape[1]
        if N.shape != (n_feat, n_feat):
            raise ValueError(f"noise_cov is {N.shape}, X has {n_feat} features")
        if not np.allclose(N, N.T, rtol=0, atol=1e-15 * np.abs(N).max()):
            raise ValueError("noise_cov is not symmetric")
        N = (N + N.T) / 2
        s, U = np.linalg.eigh(N)
        if s.min() <= 0:
            raise ValueError(f"noise_cov is not positive definite (smallest eigenvalue {s.min():.3g})")
        W = U / np.sqrt(s)                       # N^-1/2 (columns scaled)
        self.mean_ = X.mean(axis=0)
        S = np.cov(X, rowvar=False)
        C = W.T @ S @ W
        lam, V = np.linalg.eigh((C + C.T) / 2)
        order = np.argsort(lam)[::-1]
        lam, V = lam[order], V[:, order]
        comps = (W @ V).T                        # rows = components
        idx = np.argmax(np.abs(comps), axis=1)
        signs = np.sign(comps[np.arange(len(comps)), idx])
        comps *= signs[:, None]
        k = n_feat if self.n_components is None else int(self.n_components)
        if not 1 <= k <= n_feat:
            raise ValueError(f"n_components={k} outside 1..{n_feat}")
        self.eigenvalues_ = lam
        self.components_ = comps[:k]
        self.n_components_ = k
        self.n_features_in_ = n_feat
        self.noise_condition_number_ = float(s.max() / s.min())
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=np.float64)
        if X.shape[1] != self.n_features_in_:
            raise ValueError(f"X has {X.shape[1]} features, MNF was fitted with {self.n_features_in_}")
        return (X - self.mean_) @ self.components_.T

    def fit_transform(self, X, y=None):
        return self.fit(X, y).transform(X)

    def __repr__(self):
        return f"MNF(n_components={self.n_components}, noise_cov=<{np.shape(self.noise_cov)}>)"
