"""Phase 6 C18 (v01) analysis: heterogeneity distributions, pixel-size sensitivity of the native reference, descriptive
BA by heterogeneity bin (no tests), and the circular map-share secondary. Env: BioScape_SK_202511.

Usage: python c18_analysis_v01.py <out_dir>
Inputs (read-only): C18 run c18_heterogeneity_v01_20261122_154946 (scores + thresholds written BEFORE this join;
thresholds are only read here, never recomputed), Phase 3 points run (own-fold predictions).
Cells: coarse cells with Phase 3 status coarse_invalid are dropped (as in Chapter 4); 10 m rows of cubes with native
pixel >= 10 m have no cell score (single pixel) and are therefore outside the 10 m bins (reported).
BA = mean recall over the classes present in the bin (row level); bins with a class < 10 rows are flagged.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import config as C  # noqa: E402
C18 = C.path("outputs_dir") / C.run("c18_scores")
PTS = C.path("outputs_dir") / C.run("points_full") / "predictions_rows.csv"
MODELS = ["Raw (~5.0nm)", "LDA", "AB FE all", "PCA"]
SCALE_OF_RES = {"native": "native3x3", "10m": "10m", "20m": "20m", "30m": "30m", "60m": "60m"}
SCORES = {"sam_rad": "SAM (mixed cover)", "bright_cv": "brightness CV (shadow / gaps)"}
SHORT = {0: "P", 1: "E", 2: "A", 3: "IF", 4: "FB", 5: "RV"}
PX_BINS = [0, 4, 5, 6, 8, 99]
MIN_CLASS_ROWS = 10


def rc(p, **kw):
    return pd.read_csv(p, float_precision="round_trip", low_memory=False, **kw)


def ba(y, p):
    rec = [np.mean(p[y == c] == c) for c in np.unique(y)]
    return float(np.mean(rec))


def main(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    thr_path = C18 / "c18_thresholds_v01.json"
    thr = json.loads(thr_path.read_text())
    assert thr["written_before_any_prediction_join"]
    meta = {"thresholds_file": str(thr_path), "thresholds_md5": hashlib.md5(thr_path.read_bytes()).hexdigest(),
            "thresholds": {k: thr[k]["threshold"] for k in SCORES}}
    sc = rc(C18 / "c18_scores_v01.csv")
    pr = rc(PTS, usecols=["row_id", "fold", "resolution", "representation", "true", "predicted", "status",
                          "native_res_m"])
    cls = pr.drop_duplicates("row_id").set_index("row_id")["true"]
    sc["cls"] = sc.row_id.map(cls).map(SHORT)
    # Phase 3 cell validity (coarse_invalid) per row x resolution, from the Raw rows
    st = pr[pr.representation == "Raw (~5.0nm)"].set_index(["row_id", "resolution"]).status
    sc["resolution"] = sc.scale.map({v: k for k, v in SCALE_OF_RES.items()})
    sc["p3_status"] = [st.get((r, s)) for r, s in zip(sc.row_id, sc.resolution)]
    use = sc[sc.p3_status != "coarse_invalid"].copy()
    L = [f"thresholds (read, md5 {meta['thresholds_md5']}): " + json.dumps(meta["thresholds"])]
    L.append(f"rows {sc.row_id.nunique()}; cells dropped as coarse_invalid: "
             f"{(sc.p3_status == 'coarse_invalid').groupby(sc.scale).sum().to_dict()}; "
             f"10 m cells without score (native >= 10 m): {int(sc[(sc.scale == '10m')].sam_rad.isna().sum())}")

    # ── 1. distributions and heterogeneous shares ───────────────────────────────────────────────────────────────
    rows = []
    order = ["native3x3", "10m", "20m", "30m", "60m"]
    for s in SCORES:
        t = thr[s]["threshold"]
        for (scale, c), d in use.groupby(["scale", "cls"]):
            v = d[s].dropna()
            rows.append({"score": s, "scale": scale, "class": c, "n": len(v), "median": v.median(),
                         "q1": v.quantile(.25), "q3": v.quantile(.75), "p90": v.quantile(.9),
                         "pct_heterogeneous": 100 * (v > t).mean()})
        for scale, d in use.groupby("scale"):
            v = d[s].dropna()
            rows.append({"score": s, "scale": scale, "class": "all", "n": len(v), "median": v.median(),
                         "q1": v.quantile(.25), "q3": v.quantile(.75), "p90": v.quantile(.9),
                         "pct_heterogeneous": 100 * (v > t).mean()})
    dist = pd.DataFrame(rows)
    dist["scale"] = pd.Categorical(dist.scale, order)
    dist = dist.sort_values(["score", "class", "scale"])
    dist.to_csv(out / "c18_distribution_v01.csv", index=False)
    for s in SCORES:
        piv = dist[dist.score == s].pivot_table(index="class", columns="scale", values="pct_heterogeneous",
                                                observed=False).round(1)
        L.append(f"\n% heterogeneous ({s} > {thr[s]['threshold']:.4f}), class x scale:\n{piv.to_string()}")
        med = dist[dist.score == s].pivot_table(index="class", columns="scale", values="median",
                                                observed=False).round(3)
        L.append(f"median {s}, class x scale:\n{med.to_string()}")

    # ── 2. pixel-size sensitivity of the native reference ───────────────────────────────────────────────────────
    nat = use[use.scale == "native3x3"].copy()
    nat["px_bin"] = pd.cut(nat.native_px_m, PX_BINS, right=False)
    sens = []
    for s in SCORES:
        rho, p = spearmanr(nat.native_px_m, nat[s])
        g = nat.groupby("px_bin", observed=True)[s]
        tb = g.quantile(0.9)
        for b, d in nat.groupby("px_bin", observed=True):
            sens.append({"score": s, "px_bin": str(b), "n_rows": len(d), "median_native3x3": d[s].median(),
                         "p90_in_bin": tb[b], "pooled_threshold": thr[s]["threshold"],
                         "pct_above_pooled": 100 * (d[s] > thr[s]["threshold"]).mean(),
                         "spearman_rho_px_vs_score": rho})
        # share heterogeneous at each scale with bin-specific thresholds (by the row's native pixel size)
        u = use.copy()
        u["px_bin"] = pd.cut(u.native_px_m, PX_BINS, right=False)
        u["thr_bin"] = u.px_bin.map(tb).astype(float)
        for scale, d in u.groupby("scale"):
            v = d.dropna(subset=[s])
            sens.append({"score": s, "px_bin": f"ALL rows at {scale}: bin-specific vs pooled threshold",
                         "n_rows": len(v), "pct_above_pooled": 100 * (v[s] > thr[s]["threshold"]).mean(),
                         "pct_above_bin_specific": 100 * (v[s] > v.thr_bin).mean()})
        L.append(f"\npixel size vs native 3x3 {s}: Spearman rho {rho:.3f} (p {p:.2g}); "
                 f"median by bin {g.median().round(4).to_dict()}; p90 by bin {tb.round(4).to_dict()}")
    sens = pd.DataFrame(sens)
    sens.to_csv(out / "c18_pixel_size_sensitivity_v01.csv", index=False)
    L.append(sens[sens.px_bin.str.startswith("ALL")].round(1).to_string(index=False))

    # ── 3. BA by heterogeneity bin (descriptive; thresholds fixed beforehand) ───────────────────────────────────
    p = pr[pr.representation.isin(MODELS) & (pr.status != "coarse_invalid")].copy()
    p["scale"] = p.resolution.map(SCALE_OF_RES)
    p = p.merge(use[["row_id", "scale"] + list(SCORES)], on=["row_id", "scale"], how="left")
    p["eval_set"] = np.where(p.fold == 0, "holdout", "CV")
    res = []
    for s in SCORES:
        t = thr[s]["threshold"]
        q = p.dropna(subset=[s]).copy()
        q["bin"] = np.where(q[s] > t, "heterogeneous", "homogeneous")
        for (m, r, e, b), d in q.groupby(["representation", "resolution", "eval_set", "bin"]):
            y, yp = d["true"].to_numpy(), d.predicted.to_numpy()
            cnt = pd.Series(y).value_counts()
            res.append({"score": s, "model": m, "resolution": r, "eval_set": e, "bin": b, "n_rows": len(d),
                        "n_classes": len(cnt), "min_class_rows": int(cnt.min()),
                        "flag_small": bool(cnt.min() < MIN_CLASS_ROWS or len(cnt) < 6), "BA": ba(y, yp),
                        "OA": float(np.mean(y == yp))})
        # pooled holdout + CV too (all rows, own fold)
        for (m, r, b), d in q.groupby(["representation", "resolution", "bin"]):
            y, yp = d["true"].to_numpy(), d.predicted.to_numpy()
            cnt = pd.Series(y).value_counts()
            res.append({"score": s, "model": m, "resolution": r, "eval_set": "all (own fold)", "bin": b,
                        "n_rows": len(d), "n_classes": len(cnt), "min_class_rows": int(cnt.min()),
                        "flag_small": bool(cnt.min() < MIN_CLASS_ROWS or len(cnt) < 6), "BA": ba(y, yp),
                        "OA": float(np.mean(y == yp))})
    res = pd.DataFrame(res)
    res.to_csv(out / "c18_ba_by_bin_v01.csv", index=False)
    for s in SCORES:
        for e in ("CV", "holdout"):
            v = res[(res.score == s) & (res.eval_set == e)].copy()
            v["cell"] = v.BA.round(3).astype(str) + np.where(v.flag_small, "*", "") + " (" + v.n_rows.astype(str) + ")"
            piv = v.pivot_table(index=["representation" if False else "model", "bin"], columns="resolution",
                                values="cell", aggfunc="first")[["native", "10m", "20m", "30m", "60m"]]
            L.append(f"\nBA by {s} bin, {e} rows (n rows; * = a class < {MIN_CLASS_ROWS} rows or missing):\n"
                     + piv.to_string())

    # ── 4. circular secondary: share of the cell's native pixels mapped to the row's class (final Raw / LDA) ────
    circ = []
    for (scale, c), d in use.groupby(["scale", "cls"]):
        for k in ("share_raw", "share_lda"):
            v = d[k].dropna()
            circ.append({"scale": scale, "class": c, "map": k.split("_")[1], "n": len(v), "median_share": v.median(),
                         "mean_share": v.mean(), "pct_cells_share_ge_0.5": 100 * (v >= 0.5).mean()})
    circ = pd.DataFrame(circ)
    circ["scale"] = pd.Categorical(circ.scale, order)
    circ = circ.sort_values(["map", "class", "scale"])
    circ.to_csv(out / "c18_circular_share_v01.csv", index=False)
    for k in ("raw", "lda"):
        piv = circ[circ["map"] == k].pivot_table(index="class", columns="scale", values="mean_share",
                                              observed=False).round(3)
        L.append(f"\nCIRCULAR (final {k} map; training rows were seen by the final model): mean share of the cell's "
                 f"classified native pixels assigned to the row's class:\n{piv.to_string()}")
    (out / "c18_analysis_meta_v01.json").write_text(json.dumps(meta, indent=1))
    txt = "\n".join(L)
    (out / "c18_analysis_log_v01.txt").write_text(txt, encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main(sys.argv[1])
