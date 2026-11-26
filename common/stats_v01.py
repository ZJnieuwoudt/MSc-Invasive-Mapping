"""Statistical testing helpers for Phase 4 (supervisor item f).

McNemar (exact binomial when b + c < 25, else chi-square with Edwards continuity correction), Cochran's Q,
Holm step-down adjustment, a fold-stratified cluster (block) bootstrap built on block-level count tables
(common random numbers: one weight matrix is reused for every model), metrics from count tables (OA, BA,
macro-F1, per-class recall / precision / F1), the paired bootstrap test of a metric difference (null-centred
two-sided p, percentile CI), the compact letter display (Piepho 2004 insert-absorb), and the per-point
aggregation rule of control_16 (`score_points`: mean class probability over a point's rows, argmax, first max wins).

No scikit-learn / statsmodels dependency; numpy + scipy only. Unit tests: common/test_stats_v01.py.
"""
from __future__ import annotations

import string

import numpy as np
from scipy import stats

EXACT_THRESHOLD = 25  # McNemar: exact binomial when the number of discordant pairs is below this


# ── McNemar / Cochran's Q / Holm ──────────────────────────────────────────────────────────────────────────────────

def mcnemar(correct_a, correct_b, exact_threshold=EXACT_THRESHOLD):
    """Paired McNemar test on two boolean correctness vectors (same units, same order).

    b = A correct & B wrong, c = A wrong & B correct, n = b + c.
    n == 0           -> p = 1 (no discordant pairs), method 'none'
    n <  threshold   -> exact two-sided binomial test of b ~ Bin(n, 0.5), method 'exact'
    otherwise        -> chi2 = (|b - c| - 1)^2 / n on 1 df (Edwards continuity correction), method 'chi2_cc'
    """
    a = np.asarray(correct_a, dtype=bool)
    b_ = np.asarray(correct_b, dtype=bool)
    assert a.shape == b_.shape and a.ndim == 1
    b = int(np.sum(a & ~b_))
    c = int(np.sum(~a & b_))
    n = b + c
    if n == 0:
        return {"b": b, "c": c, "n_discordant": 0, "method": "none", "statistic": 0.0, "p": 1.0}
    if n < exact_threshold:
        p = float(stats.binomtest(b, n, 0.5, alternative="two-sided").pvalue)
        return {"b": b, "c": c, "n_discordant": n, "method": "exact", "statistic": float("nan"), "p": min(1.0, p)}
    chi2 = (abs(b - c) - 1.0) ** 2 / n
    return {"b": b, "c": c, "n_discordant": n, "method": "chi2_cc", "statistic": float(chi2),
            "p": float(stats.chi2.sf(chi2, 1))}


def cochran_q(correct):
    """Cochran's Q for k related binary samples. `correct`: (n_units, k) boolean/0-1 matrix.

    Q = (k - 1) * (k * sum_j T_j^2 - N^2) / (k * N - sum_i R_i^2), chi-square on k - 1 df.
    Returns Q = 0, p = 1 when every unit has identical outcomes across the k models (denominator 0).
    """
    X = np.asarray(correct, dtype=float)
    assert X.ndim == 2 and X.shape[1] >= 2
    k = X.shape[1]
    T = X.sum(axis=0)
    R = X.sum(axis=1)
    N = X.sum()
    den = k * N - np.sum(R ** 2)
    if den == 0:
        return {"Q": 0.0, "df": k - 1, "p": 1.0, "k": k, "n": X.shape[0]}
    Q = (k - 1) * (k * np.sum(T ** 2) - N ** 2) / den
    return {"Q": float(Q), "df": k - 1, "p": float(stats.chi2.sf(Q, k - 1)), "k": k, "n": X.shape[0]}


def holm(pvals):
    """Holm step-down adjusted p-values (monotone, capped at 1). NaNs are passed through and not counted."""
    p = np.asarray(pvals, dtype=float)
    out = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    m = int(ok.sum())
    if m == 0:
        return out
    pv = p[ok]
    order = np.argsort(pv, kind="mergesort")
    adj = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * pv[idx])
        adj[idx] = min(1.0, running)
    out[ok] = adj
    return out


# ── Block bootstrap on count tables ───────────────────────────────────────────────────────────────────────────────

def block_bootstrap_weights(block_strata, n_boot, seed):
    """Fold-stratified cluster bootstrap weights.

    block_strata: 1-D array, stratum (fold) of each block (index = block index).
    Within each stratum with m blocks, m blocks are drawn with replacement; the weight of a block is the number
    of times it was drawn. Returns an (n_boot, n_blocks) int32 matrix. Deterministic for a given seed.
    """
    s = np.asarray(block_strata)
    rng = np.random.default_rng(seed)
    W = np.zeros((n_boot, len(s)), dtype=np.int32)
    for st in np.unique(s):  # sorted order -> reproducible
        idx = np.flatnonzero(s == st)
        draws = rng.integers(0, len(idx), size=(n_boot, len(idx)))
        for b in range(n_boot):
            W[b, idx] = np.bincount(draws[b], minlength=len(idx))
    return W


def block_tables(block_idx, n_blocks, y_true, y_pred, n_classes):
    """Per-block count tables: TP[b, c], T[b, c] (true count), P[b, c] (predicted count). float64."""
    bi = np.asarray(block_idx, dtype=int)
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_pred, dtype=int)
    TP = np.zeros((n_blocks, n_classes))
    T = np.zeros((n_blocks, n_classes))
    P = np.zeros((n_blocks, n_classes))
    np.add.at(T, (bi, yt), 1)
    np.add.at(P, (bi, yp), 1)
    hit = yt == yp
    np.add.at(TP, (bi[hit], yt[hit]), 1)
    return TP, T, P


def metrics_from_counts(TP, T, P):
    """Metrics from class count totals (last axis = class). Leading axes are broadcast (e.g. bootstrap axis).

    OA = sum TP / sum T. recall_c = TP_c / T_c (NaN if T_c = 0). precision_c = TP_c / P_c (NaN if P_c = 0).
    F1_c = 2 TP_c / (T_c + P_c) (NaN if both 0; equals sklearn's F1 with zero_division=0 for present labels).
    BA = mean of recall over classes present in y_true (sklearn convention). macro-F1 = mean F1 over classes
    present in y_true or y_pred (sklearn's label set).
    """
    TP, T, P = (np.asarray(a, dtype=float) for a in (TP, T, P))
    with np.errstate(invalid="ignore", divide="ignore"):
        rec = np.where(T > 0, TP / T, np.nan)
        prec = np.where(P > 0, TP / P, np.nan)
        f1 = np.where((T + P) > 0, 2 * TP / (T + P), np.nan)
        oa = TP.sum(-1) / T.sum(-1)
    return {"OA": oa, "BA": np.nanmean(rec, axis=-1), "macro_F1": np.nanmean(f1, axis=-1),
            "recall": rec, "precision": prec, "F1": f1}


def boot_metrics(W, tables):
    """Bootstrap metric distributions. W: (B, n_blocks); tables: (TP, T, P) each (n_blocks, K)."""
    TP, T, P = tables
    Wf = W.astype(float)
    return metrics_from_counts(Wf @ TP, Wf @ T, Wf @ P)


def percentile_ci(samples, alpha=0.05):
    s = np.asarray(samples, dtype=float)
    return (float(np.nanpercentile(s, 100 * alpha / 2, axis=0)), float(np.nanpercentile(s, 100 * (1 - alpha / 2), axis=0)))


def paired_boot_test(est_a, est_b, boot_a, boot_b, alpha=0.05):
    """Paired bootstrap test of delta = A - B (same resamples for A and B).

    p = (1 + #{|delta* - delta_hat| >= |delta_hat|}) / (B + 1)   (null-centred, two-sided)
    CI = percentile interval of delta*.
    """
    d_hat = float(est_a - est_b)
    d = np.asarray(boot_a, dtype=float) - np.asarray(boot_b, dtype=float)
    d = d[~np.isnan(d)]
    B = len(d)
    p = (1 + int(np.sum(np.abs(d - d_hat) >= abs(d_hat) - 1e-15))) / (B + 1)
    lo, hi = percentile_ci(d, alpha)
    return {"delta": d_hat, "ci_lo": lo, "ci_hi": hi, "p": float(min(1.0, p)), "n_boot": B}


# ── Compact letter display ────────────────────────────────────────────────────────────────────────────────────────

def cld(names, sig_pairs):
    """Compact letter display (Piepho 2004 insert-and-absorb).

    names: treatments in display order (best first -> gets 'a').
    sig_pairs: iterable of (name_i, name_j) declared significantly different.
    Returns {name: letters}. Treatments sharing a letter are not significantly different.
    """
    names = list(names)
    pos = {n: i for i, n in enumerate(names)}
    cols = [set(range(len(names)))]
    for a, b in sig_pairs:
        i, j = pos[a], pos[b]
        new = []
        for col in cols:
            if i in col and j in col:
                new.append(col - {j})
                new.append(col - {i})
            else:
                new.append(col)
        # absorb: drop duplicates and columns contained in another column
        uniq = []
        for col in sorted(new, key=len, reverse=True):
            if not any(col <= u for u in uniq):
                uniq.append(col)
        cols = uniq
    cols.sort(key=lambda c: (min(c), sorted(c)))
    letters = string.ascii_lowercase + string.ascii_uppercase
    out = {n: "" for n in names}
    for li, col in enumerate(cols):
        for i in sorted(col):
            out[names[i]] += letters[li]
    return out


# ── Per-point aggregation (control_16 score_points rule) ─────────────────────────────────────────────────────────

def point_aggregate(target_fid, y_true, prob):
    """Mean class probability over a point's rows, argmax (first max). Returns (fids sorted, y_true, y_pred).

    Uses pandas groupby().mean() exactly as control_16 `score_points` does, so exact ties break identically.
    """
    import pandas as pd
    prob = np.asarray(prob, dtype=float)
    cols = list(range(prob.shape[1]))
    df = pd.DataFrame(prob, columns=cols)
    df["TARGET_FID"] = np.asarray(target_fid)
    df["true"] = np.asarray(y_true)
    g = df.groupby("TARGET_FID")
    assert (g.true.nunique() == 1).all(), "a point has more than one class"
    mean = g[cols].mean()
    true = g.true.first().loc[mean.index]
    return mean.index.values, true.values.astype(int), mean.values.argmax(axis=1)
