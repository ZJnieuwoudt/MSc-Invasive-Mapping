"""Phase 3: consistency check + report tables (v02 = v01 with every CSV read using float_precision="round_trip").

v01 read CSVs with pandas' default fast float parser, which is not exact (1 ulp): PCA cv3 macro-F1 0.45757301061833133 was
read as 0.4575730106183313 and failed the exact comparison against results.json. Outputs: *_v02 files (v01 kept).


Run in BioScape_SK_202511:
    python points_full_report_v01.py <points run folder>
Exit code 0 = consistency PASS for every representation x fit; 1 = at least one FAIL (map mode must not start).

CONSISTENCY CHECK (native resolution vs control_16 Chapter 3, RF Standard, 9 representations x 5 fits):
  - the same row_ids (the fit's evaluation rows: fold k for cvk, fold 0 for final)
  - prob_0..5 bit-identical (np.array_equal) and predicted == pred
  - row-level OA / BA / macro-F1 == results.json (final: test_score; cvk: train_score *_folds[k-1]), exact
  - point-level OA / BA / macro-F1 == results.json per_point blocks, exact
Writes into the run folder: consistency_check.csv, report_tables.md (appended to PHASE3_REPORT.md by hand/caller).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from common import config as C  # noqa: E402
RUN16 = C.path("scoring_dir") / C.run("control16")
REPS = ["Raw (~5.0nm)", "PCA", "LDA", "ICA", "MNF", "AB FE all", "SIM S2A-MSI (10)", "SIM S2A-MSI 10m (4)",
        "SIM EnMAP (215)"]
FITS = ["cv1", "cv2", "cv3", "cv4", "final"]
RES = ["native", "10m", "20m", "30m", "60m"]
METRIC_KEYS = {"OA": "accuracy", "BA": "balanced_accuracy", "macro_F1": "f1_macro"}
PC = [f"prob_{c}" for c in range(6)]
CLASS_SHORT = {0: "P", 1: "E", 2: "A", 3: "IF", 4: "FB", 5: "RV"}


def consistency(run):
    pred = pd.read_csv(run / "predictions_rows.csv", float_precision="round_trip")
    acc = pd.read_csv(run / "accuracy_summary.csv", float_precision="round_trip")
    ref = pd.read_csv(RUN16 / "predictions.csv.gz", float_precision="round_trip")
    ref = ref[ref.rf_config == "RF Standard"]
    res16 = json.loads((RUN16 / "results.json").read_text(encoding="utf-8"))
    out = []
    for rep in REPS:
        for fit in FITS:
            a = pred[(pred.representation == rep) & (pred.fit == fit) & (pred.resolution == "native")].sort_values("row_id")
            b = ref[(ref.representation == rep) & (ref.fit == fit)].sort_values("row_id")
            rec = {"representation": rep, "fit": fit, "n_rows_v110": len(a), "n_rows_c16": len(b)}
            rec["rows_equal"] = bool(np.array_equal(a.row_id.values, b.row_id.values))
            rec["prob_bit_identical"] = bool(rec["rows_equal"] and np.array_equal(a[PC].values, b[PC].values))
            rec["pred_equal"] = bool(rec["rows_equal"] and np.array_equal(a.predicted.values.astype(int), b.pred.values))
            r = res16[rep]["RF Standard"]
            for level in ("row", "point"):
                s = acc[(acc.representation == rep) & (acc.fit == fit) & (acc.resolution == "native")
                        & (acc.subset == "all") & (acc.level == level)].iloc[0]
                if fit == "final":
                    src = r["test_score"] if level == "row" else r["test_score"]["per_point"]
                    refv = {k: src[v] for k, v in METRIC_KEYS.items()}
                else:
                    src = r["train_score"] if level == "row" else r["train_score"]["per_point"]
                    k_ = int(fit[2:]) - 1
                    refv = {k: src[f"{v}_folds"][k_] for k, v in METRIC_KEYS.items()}
                for k in METRIC_KEYS:
                    rec[f"{level}_{k}_v110"] = s[k]
                    rec[f"{level}_{k}_c16"] = refv[k]
                rec[f"{level}_metrics_equal"] = all(float(s[k]) == float(refv[k]) for k in METRIC_KEYS)
            rec["PASS"] = all(rec[k] for k in ["rows_equal", "prob_bit_identical", "pred_equal",
                                                "row_metrics_equal", "point_metrics_equal"])
            out.append(rec)
    df = pd.DataFrame(out)
    df.to_csv(run / "consistency_check_v02.csv", index=False)
    return df


def fmt_cell(cv_mean, cv_sd, hold):
    return f"{cv_mean:.3f} ± {cv_sd:.3f} / {hold:.3f}"


def tables(run, cons):
    cv = pd.read_csv(run / "accuracy_cv_vs_holdout.csv", float_precision="round_trip")
    summ = pd.read_csv(run / "accuracy_summary.csv", float_precision="round_trip")
    pcl = pd.read_csv(run / "accuracy_per_class.csv", float_precision="round_trip")
    L = []
    L.append("### Consistency check vs control_16 Chapter 3 (native, RF Standard) — `consistency_check_v02.csv`\n")
    n_pass = int(cons.PASS.sum())
    L.append(f"**{n_pass}/{len(cons)} PASS** (rows equal, prob_0..5 bit-identical, predictions equal, row- and "
             f"point-level OA/BA/macro-F1 exactly equal to results.json).\n")
    piv = cons.pivot(index="representation", columns="fit", values="PASS").loc[REPS, FITS]
    L.append("| Representation | " + " | ".join(FITS) + " |")
    L.append("|---|" + "---|" * len(FITS))
    for rep, row in piv.iterrows():
        L.append(f"| {rep} | " + " | ".join("PASS" if v else "**FAIL**" for v in row.values) + " |")
    L.append("")
    for level in ("row", "point"):
        for m in ("BA", "OA", "macro_F1"):
            L.append(f"### {m}, {level} level — CV mean ± SD (cv1–4) / holdout\n")
            L.append("| Representation | " + " | ".join(RES) + " | 10m excl. native-coarser |")
            L.append("|---|" + "---|" * (len(RES) + 1))
            for rep in REPS:
                cells = []
                for res in RES + ["10m*"]:
                    sub = "excl_native_coarser" if res == "10m*" else "all"
                    rr = "10m" if res == "10m*" else res
                    d = cv[(cv.representation == rep) & (cv.resolution == rr) & (cv.subset == sub) & (cv.level == level)]
                    cells.append(fmt_cell(d[f"{m}_cv_mean"].iloc[0], d[f"{m}_cv_sd"].iloc[0], d[f"{m}_holdout"].iloc[0])
                                 if len(d) else "—")
                L.append(f"| {rep} | " + " | ".join(cells) + " |")
            L.append("")
    # counts (identical for every representation: same rows / statuses)
    L.append("### Evaluation counts per fit and resolution (rows / points / unique coarse cells / cubes)\n")
    c = summ[(summ.representation == REPS[0]) & (summ.level == "row")]
    L.append("| Fit | Resolution | Subset | n_rows | n_points | n_unique_cells | n_cubes | rows native-coarser |")
    L.append("|---|---|---|---|---|---|---|---|")
    for _, r in c.iterrows():
        L.append(f"| {r.fit} | {r.resolution} | {r.subset} | {r.n_rows} | {r.n_points} | {r.n_unique_cells} | "
                 f"{r.n_cubes} | {r.n_rows_native_coarser} |")
    L.append("")
    # per-class recall / precision, row level, CV mean (cv1-4) and holdout
    for metric in ("recall", "precision"):
        L.append(f"### Per-class {metric}, row level — CV mean (cv1–4) / holdout\n")
        L.append("| Representation | Resolution | " + " | ".join(CLASS_SHORT.values()) + " |")
        L.append("|---|---|" + "---|" * 6)
        p = pcl[(pcl.level == "row") & (pcl.subset == "all")]
        for rep in REPS:
            for res in RES:
                q = p[(p.representation == rep) & (p.resolution == res)]
                cells = []
                for cid in range(6):
                    qc = q[q.class_id == cid]
                    cvm = qc[qc.fit != "final"][metric].mean()
                    h = qc[qc.fit == "final"][metric]
                    cells.append(f"{cvm:.2f} / {h.iloc[0]:.2f}" if len(h) else "—")
                L.append(f"| {rep} | {res} | " + " | ".join(cells) + " |")
        L.append("")
    # rule counts / flips / native pixel sizes
    rc = pd.read_csv(run / "rule_counts.csv", float_precision="round_trip")
    L.append("### Rule counts over all evaluation cells (sum over cubes; fine pixels overlapping the evaluated cells)\n")
    g = rc[rc.resolution != "native"].groupby("resolution")[
        ["n_eval_rows", "n_unique_cells", "px_ok", "px_void", "px_partial_nodata", "px_neg_rule", "px_high_rule",
         "cells_invalid_at_0.5", "cells_invalid_at_0.25", "cells_invalid_at_0.75"]].sum()
    L.append(md(g.astype(int)))
    n = rc[rc.resolution == "native"][["px_ok", "px_void", "px_partial_nodata", "px_neg_rule", "px_high_rule"]].sum()
    L.append(f"\nNative (table rows of the processed cubes, by table status, parity gate): "
             + ", ".join(f"{k[3:]} {int(v)}" for k, v in n.items()) + ".\n")
    fl = pd.read_csv(run / "validity_threshold_flips.csv", float_precision="round_trip")
    L.append("### Validity flips of evaluation rows at 0.25 / 0.75 (decided 0.5; counts only, all fits)\n")
    L.append(md(fl.groupby(["resolution", "threshold"])[["n_rows", "rows_valid_at_decided", "rows_valid_at_threshold",
                                                           "rows_changing", "unique_cells_changing"]].sum()))
    L.append("")
    dist = pd.read_csv(run / "native_pixel_size_distribution.csv", float_precision="round_trip")
    L.append("### Native pixel size of the evaluation rows (m)\n")
    L.append(md(dist.pivot(index="native_res_bin", columns="fit", values="n_rows").fillna(0).astype(int)))
    s = pd.read_csv(run / "native_pixel_size_summary.csv", float_precision="round_trip").iloc[0]
    L.append(f"\nAll evaluation rows: min {s['min']:.1f}, median {s['50%']:.1f}, mean {s['mean']:.2f}, max {s['max']:.1f} m.\n")
    (run / "report_tables_v02.md").write_text("\n".join(L), encoding="utf-8")


def md(df, index=True):
    """Markdown table without the optional 'tabulate' dependency (not installed; no installs)."""
    d = df.reset_index() if index else df
    cols = [str(c) for c in d.columns]
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    out += ["| " + " | ".join(str(v) for v in row) + " |" for row in d.itertuples(index=False)]
    return "\n".join(out)


def main():
    run = Path(sys.argv[1])
    cons = consistency(run)
    try:   # the exit code depends on the consistency check only; a table-writing error must not hide it
        tables(run, cons)
    except Exception as exc:   # noqa: BLE001
        import traceback
        traceback.print_exc()
        print(f"WARNING: report tables not written ({exc}); consistency result unaffected")
    n_fail = int((~cons.PASS).sum())
    print(f"consistency: {len(cons) - n_fail}/{len(cons)} PASS")
    if n_fail:
        print(cons[~cons.PASS].to_string())
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
