"""Unit tests for common/stats_v01.py on synthetic data with known answers.

Run in BioScape_SK_202511 (scipy + scikit-learn; statsmodels is NOT installed in either env, so McNemar is checked
against hand-computed textbook values and scipy's binomial test instead):
    python common/test_stats_v01.py
Exit code 0 = all tests pass. Output is printed (saved by the caller to test_stats_v01_output.txt).
"""
import math
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import stats_v01 as S  # noqa: E402

RESULTS = []


def check(name, cond, detail=""):
    RESULTS.append((name, bool(cond)))
    print(f"[{'PASS' if cond else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


def pairs_to_vectors(n11, b, c, n00):
    """Build correctness vectors: n11 both correct, b A-only, c B-only, n00 both wrong."""
    a = np.r_[np.ones(n11), np.ones(b), np.zeros(c), np.zeros(n00)].astype(bool)
    bb = np.r_[np.ones(n11), np.zeros(b), np.ones(c), np.zeros(n00)].astype(bool)
    return a, bb


def test_mcnemar():
    # Agresti (2002, Table 10.1, presidential approval): 794 / 150 / 86 / 570.
    # Uncorrected z^2 = (150-86)^2/236 = 17.356 (textbook value); Edwards-corrected = 63^2/236 = 16.8178.
    a, b = pairs_to_vectors(794, 150, 86, 570)
    r = S.mcnemar(a, b)
    check("McNemar b/c counts (Agresti)", (r["b"], r["c"]) == (150, 86), f"{r['b']}, {r['c']}")
    check("McNemar chi2_cc (Agresti) = 63^2/236", math.isclose(r["statistic"], 63 ** 2 / 236, rel_tol=1e-12),
          f"{r['statistic']:.6f}")
    check("McNemar uncorrected textbook 17.36 (sanity of b,c)", round(64 ** 2 / 236, 2) == 17.36)
    p_hand = 2 * stats.norm.sf(63 / math.sqrt(236))  # chi2(1) tail == two-sided normal tail of sqrt
    check("McNemar p (Agresti, cc) vs normal-tail hand value", math.isclose(r["p"], p_hand, rel_tol=1e-9),
          f"{r['p']:.6e} vs {p_hand:.6e}")
    check("McNemar method chi2_cc when n >= 25", r["method"] == "chi2_cc")
    # Exact branch: b=3, c=12, n=15 -> p = 2 * (C(15,0)+C(15,1)+C(15,2)+C(15,3)) / 2^15 = 2*576/32768
    a, b = pairs_to_vectors(40, 3, 12, 10)
    r = S.mcnemar(a, b)
    check("McNemar exact branch used when n < 25", r["method"] == "exact")
    check("McNemar exact p = 0.03515625 (hand)", math.isclose(r["p"], 2 * 576 / 32768, rel_tol=1e-12), f"{r['p']}")
    check("McNemar exact p == scipy binomtest", math.isclose(r["p"], stats.binomtest(3, 15, 0.5).pvalue, rel_tol=1e-12))
    # symmetry and degenerate
    r2 = S.mcnemar(b, a)
    check("McNemar symmetric in A/B (p)", r2["p"] == r["p"] and (r2["b"], r2["c"]) == (12, 3))
    a, b = pairs_to_vectors(10, 0, 0, 5)
    check("McNemar no discordant pairs -> p = 1", S.mcnemar(a, b)["p"] == 1.0)
    # boundary: n = 24 exact, n = 25 chi2
    check("McNemar n=24 exact / n=25 chi2_cc",
          S.mcnemar(*pairs_to_vectors(5, 12, 12, 5))["method"] == "exact"
          and S.mcnemar(*pairs_to_vectors(5, 13, 12, 5))["method"] == "chi2_cc")


def test_cochran():
    # Hand case: rows [1,1,0],[1,0,0],[1,1,1],[0,0,0],[1,0,0],[1,1,0]; T = 5,3,1; N = 9; sum R^2 = 19
    # Q = 2 * (3*35 - 81) / (27 - 19) = 6.0; p = exp(-3) (chi2, 2 df)
    X = np.array([[1, 1, 0], [1, 0, 0], [1, 1, 1], [0, 0, 0], [1, 0, 0], [1, 1, 0]])
    r = S.cochran_q(X)
    check("Cochran Q hand case = 6.0", math.isclose(r["Q"], 6.0, rel_tol=1e-12), f"{r['Q']}")
    check("Cochran p = exp(-3) (2 df)", math.isclose(r["p"], math.exp(-3), rel_tol=1e-9), f"{r['p']:.6f}")
    # k = 2 -> Q equals the uncorrected McNemar chi2 (b-c)^2/(b+c)
    rng = np.random.default_rng(1)
    for t in range(5):
        A = rng.random(300) < 0.7
        B = rng.random(300) < 0.6
        b = int(np.sum(A & ~B)); c = int(np.sum(~A & B))
        q = S.cochran_q(np.c_[A, B])["Q"]
        check(f"Cochran k=2 == uncorrected McNemar (rep {t})", math.isclose(q, (b - c) ** 2 / (b + c), rel_tol=1e-12))
    check("Cochran all-identical rows -> p = 1", S.cochran_q(np.array([[1, 1, 1], [0, 0, 0]]))["p"] == 1.0)


def test_holm():
    adj = S.holm([0.01, 0.04, 0.03, 0.005])
    check("Holm hand case [0.03, 0.06, 0.06, 0.02]", np.allclose(adj, [0.03, 0.06, 0.06, 0.02]), str(adj))
    adj = S.holm([0.5, 0.9])  # 2*0.5 = 1.0 (cap); 1*0.9 raised to 1.0 by monotonicity
    check("Holm cap at 1 + monotone", np.allclose(adj, [1.0, 1.0]), str(adj))
    adj = S.holm([0.2, 0.9])  # 2*0.2 = 0.4; max(0.4, 0.9) = 0.9
    check("Holm [0.2, 0.9] -> [0.4, 0.9]", np.allclose(adj, [0.4, 0.9]), str(adj))
    adj = S.holm([0.01, np.nan, 0.02])
    check("Holm NaN passthrough, m = 2", np.isnan(adj[1]) and np.allclose(adj[[0, 2]], [0.02, 0.02]), str(adj))


def test_metrics_vs_sklearn():
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, precision_score, recall_score
    rng = np.random.default_rng(7)
    K = 6
    yt = rng.integers(0, K, 2000)
    yp = np.where(rng.random(2000) < 0.6, yt, rng.integers(0, K, 2000))
    blk = rng.integers(0, 50, 2000)
    TP, T, P = S.block_tables(blk, 50, yt, yp, K)
    m = S.metrics_from_counts(TP.sum(0), T.sum(0), P.sum(0))
    ok = (math.isclose(m["OA"], accuracy_score(yt, yp), rel_tol=1e-12)
          and math.isclose(m["BA"], balanced_accuracy_score(yt, yp), rel_tol=1e-12)
          and math.isclose(m["macro_F1"], f1_score(yt, yp, average="macro"), rel_tol=1e-12)
          and np.allclose(m["recall"], recall_score(yt, yp, average=None))
          and np.allclose(m["precision"], precision_score(yt, yp, average=None))
          and np.allclose(m["F1"], f1_score(yt, yp, average=None)))
    check("metrics_from_counts == sklearn (OA, BA, macro-F1, per-class)", ok)
    W1 = np.ones((3, 50), dtype=np.int32)
    bm = S.boot_metrics(W1, (TP, T, P))
    check("boot_metrics with unit weights == point estimate", np.allclose(bm["BA"], m["BA"]))
    # class missing from predictions: precision NaN, F1 = 0 (sklearn zero_division=0 gives 0 as well)
    yp2 = np.where(yp == 5, 4, yp)
    TP, T, P = S.block_tables(blk, 50, yt, yp2, K)
    m2 = S.metrics_from_counts(TP.sum(0), T.sum(0), P.sum(0))
    check("macro-F1 with a never-predicted class == sklearn",
          math.isclose(m2["macro_F1"], f1_score(yt, yp2, average="macro", zero_division=0), rel_tol=1e-12))


def test_bootstrap_weights():
    strata = np.repeat([0, 1, 2, 3, 4], [5, 8, 3, 10, 4])
    W1 = S.block_bootstrap_weights(strata, 200, 42)
    W2 = S.block_bootstrap_weights(strata, 200, 42)
    W3 = S.block_bootstrap_weights(strata, 200, 43)
    check("bootstrap reproducible under SEED", np.array_equal(W1, W2))
    check("bootstrap differs for another seed", not np.array_equal(W1, W3))
    sizes = np.bincount(strata)
    per = np.stack([W1[:, strata == s].sum(1) for s in range(5)], 1)
    check("fold strata preserved (blocks drawn per stratum = stratum size)", np.all(per == sizes[None, :]))
    check("mean weight ~ 1", abs(W1.mean() - 1) < 0.05, f"{W1.mean():.3f}")


def test_paired_boot_test():
    r = S.paired_boot_test(0.6, 0.5, np.array([0.5, 0.6, 0.7, 0.55, 0.65]), np.full(5, 0.5))
    # delta_hat = 0.1; delta* = 0, .1, .2, .05, .15; |d*-0.1| >= 0.1 for 0 and .2 -> p = (1+2)/(5+1) = 0.5
    check("paired_boot_test hand p = 0.5", math.isclose(r["p"], 0.5), f"{r['p']}")
    check("paired_boot_test CI ordered", r["ci_lo"] <= r["delta"] <= r["ci_hi"])


def simulate(rng, n_blocks, strata_n, eff_a, eff_b, K=6, pts=(1, 12), shared_u=True):
    """Clustered synthetic data: each block has a random class mix and a random block effect on correctness."""
    blk_stratum = rng.integers(0, strata_n, n_blocks)
    rows = []
    for b in range(n_blocks):
        n = rng.integers(*pts)
        cls = rng.integers(0, K, n)
        u = rng.normal(0, 1.0)  # shared block effect (spatial dependence)
        pa = 1 / (1 + np.exp(-(eff_a[cls] + u)))
        pb = 1 / (1 + np.exp(-(eff_b[cls] + u)))
        uu = rng.random(n)  # same uniform -> positively correlated A/B correctness (paired)
        ca = uu < pa
        cb = (uu if shared_u else rng.random(n)) < pb
        wrong = (cls + 1) % K
        rows.append(np.c_[np.full(n, b), cls, np.where(ca, cls, wrong), np.where(cb, cls, wrong)])
    R = np.vstack(rows)
    return blk_stratum, R[:, 0], R[:, 1], R[:, 2], R[:, 3]


def test_coverage():
    K = 6
    eff_a = np.linspace(0.2, 1.6, K)
    eff_b = eff_a - 0.25
    rng = np.random.default_rng(42)
    # "true" delta BA from a very large simulation
    _, bi, yt, ya, yb = simulate(rng, 60000, 5, eff_a, eff_b)
    true_d = (S.metrics_from_counts(*[t.sum(0) for t in S.block_tables(bi, 60000, yt, ya, K)])["BA"]
              - S.metrics_from_counts(*[t.sum(0) for t in S.block_tables(bi, 60000, yt, yb, K)])["BA"])
    cover, null_rej = 0, 0
    n_rep, nb = 200, 150
    for r in range(n_rep):
        st, bi, yt, ya, yb = simulate(rng, nb, 5, eff_a, eff_b)
        W = S.block_bootstrap_weights(st, 1000, 1000 + r)
        ta, tb = S.block_tables(bi, nb, yt, ya, K), S.block_tables(bi, nb, yt, yb, K)
        ea = S.metrics_from_counts(*[t.sum(0) for t in ta])["BA"]
        eb = S.metrics_from_counts(*[t.sum(0) for t in tb])["BA"]
        res = S.paired_boot_test(ea, eb, S.boot_metrics(W, ta)["BA"], S.boot_metrics(W, tb)["BA"])
        cover += res["ci_lo"] <= true_d <= res["ci_hi"]
        # null: two models with the same per-class effects, independent row-level noise (true dBA = 0)
        st2, bi2, yt2, ya2, yb2 = simulate(rng, nb, 5, eff_a, eff_a, shared_u=False)
        W2 = S.block_bootstrap_weights(st2, 1000, 5000 + r)
        t1, t2 = S.block_tables(bi2, nb, yt2, ya2, K), S.block_tables(bi2, nb, yt2, yb2, K)
        e1 = S.metrics_from_counts(*[t.sum(0) for t in t1])["BA"]
        e2 = S.metrics_from_counts(*[t.sum(0) for t in t2])["BA"]
        rn = S.paired_boot_test(e1, e2, S.boot_metrics(W2, t1)["BA"], S.boot_metrics(W2, t2)["BA"])
        null_rej += rn["p"] < 0.05
    cov = cover / n_rep
    rej = null_rej / n_rep
    check("block bootstrap 95% CI coverage of a known dBA in [0.88, 0.99]", 0.88 <= cov <= 0.99,
          f"coverage {cov:.3f}, true dBA {true_d:.4f}, {n_rep} replicates x B=1000, {nb} blocks")
    check("null rejection rate at alpha 0.05 <= 0.10", rej <= 0.10, f"{rej:.3f}")


def test_cld():
    names = ["A", "B", "C"]
    check("CLD no differences -> all 'a'", S.cld(names, []) == {"A": "a", "B": "a", "C": "a"})
    check("CLD all different -> a/b/c",
          S.cld(names, [("A", "B"), ("A", "C"), ("B", "C")]) == {"A": "a", "B": "b", "C": "c"})
    check("CLD chain (only A-C) -> a / ab / b", S.cld(names, [("A", "C")]) == {"A": "a", "B": "ab", "C": "b"})
    # property test: share a letter <=> not significant, on random patterns of 6 treatments
    rng = np.random.default_rng(3)
    names = list("ABCDEF")
    ok = True
    for _ in range(300):
        sig = [p for p in combinations(names, 2) if rng.random() < 0.4]
        L = S.cld(names, sig)
        sset = {frozenset(p) for p in sig}
        for x, y in combinations(names, 2):
            share = bool(set(L[x]) & set(L[y]))
            if share == (frozenset((x, y)) in sset):
                ok = False
    check("CLD property: shared letter <=> not significant (300 random patterns)", ok)


def test_point_aggregate():
    fid = np.array([3, 3, 1, 2, 2, 2])
    yt = np.array([0, 0, 1, 2, 2, 2])
    prob = np.array([[0.6, 0.4, 0], [0.2, 0.8, 0],   # point 3: mean .4/.6 -> 1
                     [0.5, 0.5, 0],                  # point 1: exact tie -> first max -> 0
                     [0, 0, 1], [0, 1, 0], [0, 0, 1]])  # point 2: -> 2
    f, t, p = S.point_aggregate(fid, yt, prob)
    check("point_aggregate sorted fids, true, mean-argmax with first-max tie",
          list(f) == [1, 2, 3] and list(t) == [1, 2, 0] and list(p) == [0, 2, 1], f"{list(f)} {list(t)} {list(p)}")


if __name__ == "__main__":
    print("stats_v01 unit tests; numpy", np.__version__, "scipy", __import__("scipy").__version__)
    for fn in [test_mcnemar, test_cochran, test_holm, test_metrics_vs_sklearn, test_bootstrap_weights,
               test_paired_boot_test, test_cld, test_point_aggregate, test_coverage]:
        print(f"\n== {fn.__name__}")
        fn()
    n_fail = sum(not ok for _, ok in RESULTS)
    print(f"\n{len(RESULTS) - n_fail}/{len(RESULTS)} PASS")
    sys.exit(1 if n_fail else 0)
