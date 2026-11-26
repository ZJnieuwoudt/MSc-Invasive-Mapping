"""Collinearity handling of the canonical bands (Phase 2c, supervisor item h; v01).

Three fitted, joblib-persistable band operators. Each is fitted on the training rows of one fit (control_15:
the balanced X_tr, the same rows PCA / LDA / ICA / MNF are fitted on) and takes canonical-band input
(n_rows, 369) in the order of common/preprocessing.load_canonical_wavelengths().

Correlation: Pearson inter-band matrix (np.corrcoef, rowvar=False) of the fit's rows, all classes pooled.

Band-centres (variants a, b): the 13 centres of Adjorlolo et al. (2013, Table 1), each snapped to the nearest
canonical band: 470, 530, 600, 660, 700, 720, 820, 1540, 2060, 2280, 2300, 2450, 2470 nm. No additions.

Contiguous run of a centre c at threshold t (variants a, b): walk outwards from c, separately to the left and to
the right (asymmetric), and include neighbour j while r(c, j) >= t; stop at the first band below t, and stop
at a removed window (a run never crosses a canonical-band gap, preprocessing.DROP_WINDOWS_NM: 1349->1424 nm,
1800->1980 nm). Gap rule after Adjorlolo et al. (2013, Table 2): their removed windows were 1350-1460 and
1790-1960 nm and every merged range ends at a window edge.

(a) CorrMergeCentres  - MERGE (Adjorlolo et al. 2013): each centre -> one correlation-weighted average band
                        over its run; weight w_j = r(c, j) inside the run (1 at the centre), 0 outside,
                        normalised to sum 1. 13 features. transform(X) = X @ weights_.T
(b) CorrDropCentres   - DROP, same centres: keep the 13 centre bands; their run neighbours are dropped.
                        The kept set does not depend on t or on the data; only the dropped sets do.
(c) CorrGreedyDrop    - DROP, data-driven (Dormann et al. 2013): greedy pairwise filter over the whole spectrum.
                        Bands are walked in ascending wavelength (fixed, label-free, the same in every fit); a
                        band is kept only if |r| with every band already kept is < t. Gaps are irrelevant (all
                        pairs are compared). The order favours the shorter-wavelength band of a correlated pair.
"""
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

from common import preprocessing as pp

CH_VERSION = "v01"
ADJORLOLO_CENTRES_NM = (470, 530, 600, 660, 700, 720, 820, 1540, 2060, 2280, 2300, 2450, 2470)

RULES = {
    "module": "common/collinearity_v01.py",
    "module_version": CH_VERSION,
    "correlation": "Pearson inter-band matrix (np.corrcoef) of the fit's training rows (control_15: balanced "
                   "X_tr, the rows PCA/LDA/ICA/MNF are fitted on), all classes pooled",
    "centres_nm": list(ADJORLOLO_CENTRES_NM),
    "centres_source": "Adjorlolo et al. (2013), Table 1; snapped to the nearest canonical band; no additions",
    "run_rule": "contiguous, asymmetric: walk left and right from the centre while r(centre, j) >= threshold; "
                "stop at the first band below the threshold",
    "gap_rule": "a run (a) / neighbour set (b) never crosses a removed window (preprocessing.DROP_WINDOWS_NM: "
                "1349->1424 nm, 1800->1980 nm); after Adjorlolo et al. (2013, Table 2): removed windows "
                "1350-1460 and 1790-1960 nm, every merged range ends at a window edge (e.g. 1540 nm: 1470-1780 "
                "at r = 0.95/0.90; 820 nm: 730-1330 at r = 0.90; 2060 nm: 1990-2280 at r = 0.90)",
    "merge_weights": "w_j = r(centre, j) inside the run (1 at the centre), 0 outside, normalised to sum 1",
    "greedy_order": "ascending wavelength (412 -> 2501 nm), fixed and label-free, identical in every fit; "
                    "keep a band only if |r| with every band already kept is < threshold; gaps irrelevant. "
                    "Favours the shorter-wavelength band of each correlated pair",
    "greedy_reference": "Dormann et al. (2013)",
}


# ── Helpers ───────────────────────────────────────────────────────────────────────────────
def _wavelengths(wavelengths):
    wl = pp.load_canonical_wavelengths() if wavelengths is None else np.asarray(wavelengths, dtype=np.float64)
    if np.any(np.diff(wl) <= 0):
        raise ValueError("wavelengths must be strictly ascending")
    return wl


def segment_ids(wavelengths, windows=pp.DROP_WINDOWS_NM):
    """Segment index per band: a new segment starts where a drop window lies between consecutive bands."""
    wl = np.asarray(wavelengths, dtype=np.float64)
    brk = np.zeros(len(wl), dtype=int)
    for i in range(1, len(wl)):
        brk[i] = any(wl[i - 1] < hi and lo < wl[i] for lo, hi in windows)   # window overlaps the interval
    return np.cumsum(brk)


def snap_centres(centres_nm, wavelengths):
    """Index of the nearest canonical band for each centre (ties and duplicates are errors)."""
    wl = np.asarray(wavelengths, dtype=np.float64)
    idx = []
    for c in centres_nm:
        d = np.abs(wl - c)
        j = int(np.argmin(d))
        if np.sum(d == d[j]) > 1:
            raise ValueError(f"centre {c} nm is equidistant from two bands")
        idx.append(j)
    if len(set(idx)) != len(idx):
        raise ValueError("two centres snap to the same band")
    return np.array(idx)


def pearson(X):
    X = np.asarray(X, dtype=np.float64)
    r = np.corrcoef(X, rowvar=False)
    if not np.all(np.isfinite(r)):
        raise ValueError("correlation matrix has non-finite values (constant band?)")
    return r


def contiguous_run(corr, c, threshold, seg):
    """(lo, hi) inclusive band indices of the contiguous run around centre c (see module docstring)."""
    n = corr.shape[0]
    lo = c
    while lo - 1 >= 0 and seg[lo - 1] == seg[c] and corr[c, lo - 1] >= threshold:
        lo -= 1
    hi = c
    while hi + 1 < n and seg[hi + 1] == seg[c] and corr[c, hi + 1] >= threshold:
        hi += 1
    return lo, hi


def _check_X(X, n):
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 2 or X.shape[1] != n:
        raise ValueError(f"X has shape {X.shape}; expected (n_rows, {n}) canonical bands")
    return X


# ── (a) / (b): centre-based ──────────────────────────────────────────────────────────────
class _CentreBase(TransformerMixin, BaseEstimator):
    prefix = "CH"

    def __init__(self, threshold=0.99, centres_nm=ADJORLOLO_CENTRES_NM, wavelengths=None):
        self.threshold = threshold
        self.centres_nm = centres_nm
        self.wavelengths = wavelengths

    def fit(self, X, y=None):
        wl = _wavelengths(self.wavelengths)
        X = _check_X(X, len(wl))
        corr = pearson(X)
        seg = segment_ids(wl)
        cidx = snap_centres(self.centres_nm, wl)
        runs = [contiguous_run(corr, int(c), float(self.threshold), seg) for c in cidx]
        self.wavelengths_ = wl
        self.centre_idx_ = cidx
        self.runs_ = np.array(runs, dtype=int)                     # (13, 2) inclusive lo, hi
        self.corr_centres_ = corr[cidx].copy()                     # (13, n_bands) r(centre, j)
        self.n_features_in_ = len(wl)
        self.feature_names_ = [f"{self.prefix}_{wl[c]:.1f}" for c in cidx]
        self._fit_extra(corr)
        return self

    def _fit_extra(self, corr):
        pass

    def get_feature_names_out(self, input_features=None):
        return np.array(self.feature_names_, dtype=object)

    def metadata(self):
        return {**RULES, "variant": self.variant, "threshold": float(self.threshold)}


class CorrMergeCentres(_CentreBase):
    """(a) MERGE: one correlation-weighted average band per centre (Adjorlolo et al. 2013)."""
    prefix = "CHa"
    variant = "a_merge"

    def _fit_extra(self, corr):
        W = np.zeros((len(self.centre_idx_), self.n_features_in_))
        for k, (c, (lo, hi)) in enumerate(zip(self.centre_idx_, self.runs_)):
            w = corr[c, lo:hi + 1].copy()
            W[k, lo:hi + 1] = w / w.sum()
        self.weights_ = W

    def transform(self, X):
        X = _check_X(X, self.n_features_in_)
        return X @ self.weights_.T


class CorrDropCentres(_CentreBase):
    """(b) DROP, same centres: keep the 13 centre bands; run neighbours dropped."""
    prefix = "CHb"
    variant = "b_drop_centres"

    def _fit_extra(self, corr):
        self.keep_idx_ = self.centre_idx_.copy()
        self.dropped_idx_ = [np.setdiff1d(np.arange(lo, hi + 1), [c]) for c, (lo, hi) in
                             zip(self.centre_idx_, self.runs_)]

    def transform(self, X):
        X = _check_X(X, self.n_features_in_)
        return X[:, self.keep_idx_]


# ── (c): greedy pairwise filter ──────────────────────────────────────────────────────────
class CorrGreedyDrop(TransformerMixin, BaseEstimator):
    """(c) DROP, data-driven: ascending-wavelength greedy |r| < threshold filter (Dormann et al. 2013)."""
    prefix = "CHc"
    variant = "c_drop_greedy"

    def __init__(self, threshold=0.99, wavelengths=None):
        self.threshold = threshold
        self.wavelengths = wavelengths

    def fit(self, X, y=None):
        wl = _wavelengths(self.wavelengths)
        X = _check_X(X, len(wl))
        a = np.abs(pearson(X))
        t = float(self.threshold)
        keep, partner = [], np.full(len(wl), -1)
        for j in np.argsort(wl, kind="stable"):                    # ascending wavelength
            hit = [k for k in keep if a[j, k] >= t]
            if hit:
                partner[j] = hit[0]                                # first kept band that blocks j
            else:
                keep.append(int(j))
        self.wavelengths_ = wl
        self.keep_idx_ = np.array(sorted(keep), dtype=int)
        self.blocked_by_ = partner                                 # -1 for kept bands
        self.n_features_in_ = len(wl)
        self.feature_names_ = [f"{self.prefix}_{wl[k]:.1f}" for k in self.keep_idx_]
        self.abs_corr_kept_max_ = float(np.max(a[np.ix_(self.keep_idx_, self.keep_idx_)]
                                               - np.eye(len(self.keep_idx_)) * 2)) if len(keep) > 1 else 0.0
        return self

    def transform(self, X):
        X = _check_X(X, self.n_features_in_)
        return X[:, self.keep_idx_]

    def get_feature_names_out(self, input_features=None):
        return np.array(self.feature_names_, dtype=object)

    def metadata(self):
        return {**RULES, "variant": self.variant, "threshold": float(self.threshold)}
