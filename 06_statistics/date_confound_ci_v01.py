"""Phase 5: 95 % block-bootstrap CIs per acquisition date for the date-confound figure (D1). Descriptive, no tests.

Same settings as Phase 4 (common/stats_v01.py): 2 km blocks resampled with replacement within each fold
(fold-stratified), B = 10,000, SEED 42, blocks in sorted block_id order exactly as stats_tests_v01.Geometry, so the
resamples are the Phase 4 resamples. Percentile 95 % CIs.
  - recall per class x date (row level, pooled OOF, RF Standard Raw and LDA): recall* = (W @ correct_b) / (W @ n_b)
  - mean reflectance 412-565 nm (31 canonical bands, float32 storage cast) per class (P, E) x date:
    mean* = (W @ sum_b) / (W @ n_b)
Resamples in which a (class, date) cell has no rows give NaN and are ignored (count reported, nan_fraction).

Gates: point estimates == date_confound_v01 outputs; all-date row-level recall CIs == Phase 4 ci_metrics.csv
(model Raw / LDA, rowset all_rows, level row) — proves identical resamples.
Writes <outputs_dir>/date_confound_ci_v01_<ts>/. Run in BioScape_SK_202511.
"""
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from common import stats_v01 as S  # noqa: E402
from common import config as C  # noqa: E402

SEED, N_BOOT = 42, 10_000
RUN16 = C.path("scoring_dir") / C.run("control16")
SPLIT = C.path("splits_dir") / "split_metadata_v02.json"
TABLE = C.path("tables_dir") / "training_table_v05_20261118.csv"
CANON = REPO / "common" / "canonical_bands_v03.json"
OUT_ROOT = C.path("outputs_dir")
DATE = OUT_ROOT / C.run("date_confound")
STATS = OUT_ROOT / C.run("stats")
CLASS_SHORT = {0: "P", 1: "E", 2: "A", 3: "IF", 4: "FB", 5: "RV"}
GATES = {}


def md5(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def gate(name, ok, detail=""):
    GATES[name] = {"pass": bool(ok), "detail": detail}
    print(f"GATE [{'PASS' if ok else 'FAIL'}] {name} {detail}", flush=True)
    if not ok:
        raise SystemExit(name)


def ci_ratio(W, num_b, den_b):
    with np.errstate(invalid="ignore", divide="ignore"):
        s = (W @ num_b) / (W @ den_b)
    lo, hi = (np.nanpercentile(s, 2.5), np.nanpercentile(s, 97.5)) if np.isfinite(s).any() else (np.nan, np.nan)
    return float(lo), float(hi), float(np.mean(~np.isfinite(s)))


def main():
    out = OUT_ROOT / f"date_confound_ci_v01_{datetime.now():%Y%m%d_%H%M%S}"
    out.mkdir(parents=True, exist_ok=False)
    rows = pd.DataFrame(json.loads(SPLIT.read_text(encoding="utf-8"))["rows"]).sort_values("row_id")
    rows = rows.reset_index(drop=True)
    rows["date"] = rows.scid.str[3:11]
    blocks = np.array(sorted(rows.block_id.unique()))                  # as stats_tests_v01.Geometry
    bidx = {b: i for i, b in enumerate(blocks)}
    assert (rows.groupby("block_id").fold.nunique() == 1).all()
    block_fold = rows.drop_duplicates("block_id").set_index("block_id").fold.loc[blocks].values
    W = S.block_bootstrap_weights(block_fold, N_BOOT, SEED).astype(float)
    rb = rows.block_id.map(bidx).values
    nb = len(blocks)

    def per_block(mask, values=None):
        v = np.ones(mask.sum()) if values is None else values[mask]
        return np.bincount(rb[mask], weights=v, minlength=nb)

    pred = pd.read_csv(RUN16 / "predictions.csv.gz", float_precision="round_trip")
    pred = pred[pred.rf_config == "RF Standard"]
    ref_rec = pd.read_csv(DATE / "recall_by_date.csv", dtype={"date": str})
    ci4 = pd.read_csv(STATS / "ci_metrics.csv", float_precision="round_trip")
    recs = []
    for rep in ["Raw (~5.0nm)", "LDA"]:
        p = pred[pred.representation == rep].set_index("row_id").loc[rows.row_id]
        assert (p.true.values == rows.class_id.values).all()
        corr = (p.pred.values == p.true.values).astype(float)
        for c in range(6):
            for dt in sorted(rows[rows.class_id == c].date.unique()) + ["ALL"]:
                m = (rows.class_id.values == c) & ((rows.date.values == dt) if dt != "ALL" else True)
                est = corr[m].mean()
                lo, hi, nanf = ci_ratio(W, per_block(m, corr), per_block(m))
                recs.append({"representation": rep, "class": CLASS_SHORT[c], "date": dt, "n_rows": int(m.sum()),
                             "n_points": int(rows[m].TARGET_FID.nunique()), "n_blocks": int(rows[m].block_id.nunique()),
                             "recall": est, "ci_lo": lo, "ci_hi": hi, "nan_fraction": nanf})
            r = recs[-1]
            ref = ci4[(ci4.model == rep) & (ci4.rowset == "all_rows") & (ci4.level == "row") &
                      (ci4.metric == "recall") & (ci4["class"] == CLASS_SHORT[c])].iloc[0]
            gate(f"{rep} {CLASS_SHORT[c]} all dates: row recall CI == Phase 4 ci_metrics",
                 abs(r["recall"] - ref.estimate) < 1e-12 and abs(r["ci_lo"] - ref.ci_lo) < 1e-12 and
                 abs(r["ci_hi"] - ref.ci_hi) < 1e-12, f"[{r['ci_lo']:.4f}, {r['ci_hi']:.4f}]")
    rec = pd.DataFrame(recs)
    chk = rec.merge(ref_rec, on=["representation", "class", "date"], suffixes=("", "_ref"))
    gate("recall / n == date_confound_v01 recall_by_date.csv", len(chk) == len(ref_rec) and
         np.allclose(chk.recall, chk.recall_ref, rtol=0, atol=1e-15) and (chk.n_rows == chk.n_rows_ref).all())

    # reflectance 412-565 nm (P, E), as date_confound_v01
    wl = np.array(json.loads(CANON.read_text(encoding="utf-8"))["wavelengths_nm"])
    wl_sel = wl[(wl >= 412.0) & (wl <= 565.0)]
    head = pd.read_csv(TABLE, nrows=0).columns
    num = {}
    for col in head:
        try:
            num[col] = float(col)
        except ValueError:
            pass
    cols = [min(num, key=lambda c: abs(num[c] - w)) for w in wl_sel]
    t = pd.read_csv(TABLE, usecols=["row_id", "class_id", "status"] + cols, float_precision="round_trip")
    t = t.set_index("row_id").loc[rows.row_id]
    assert (t.status == "ok").all() and (t.class_id.values == rows.class_id.values).all()
    refl = t[cols].values.astype(np.float32).astype(np.float64).mean(axis=1)
    ref_refl = pd.read_csv(DATE / "refl_by_date.csv", dtype={"date": str})
    rr = []
    for c in [0, 1]:
        for dt in sorted(rows[rows.class_id == c].date.unique()):
            m = (rows.class_id.values == c) & (rows.date.values == dt)
            lo, hi, nanf = ci_ratio(W, per_block(m, refl), per_block(m))
            rr.append({"class": CLASS_SHORT[c], "date": dt, "n_rows": int(m.sum()),
                       "n_blocks": int(rows[m].block_id.nunique()), "mean_refl_412_565": refl[m].mean(),
                       "sd_rows": refl[m].std(ddof=1) if m.sum() > 1 else np.nan, "ci_lo": lo, "ci_hi": hi,
                       "nan_fraction": nanf})
    rr = pd.DataFrame(rr)
    chk = rr.merge(ref_refl[["class", "date", "mean_refl_412_565", "sd_rows"]], on=["class", "date"],
                   suffixes=("", "_ref"))
    gate("reflectance mean / SD == date_confound_v01 refl_by_date.csv", len(chk) == len(ref_refl) and
         np.allclose(chk.mean_refl_412_565, chk.mean_refl_412_565_ref, rtol=1e-12, atol=0) and
         np.allclose(chk.sd_rows, chk.sd_rows_ref, rtol=1e-12, atol=0))

    rec.to_csv(out / "recall_by_date_ci.csv", index=False)
    rr.to_csv(out / "refl_by_date_ci.csv", index=False)
    (out / "run_metadata.json").write_text(json.dumps({
        "created": datetime.now().isoformat(timespec="seconds"),
        "script": "Pipeline_continuity_tests/Phase5/date_confound_ci_v01.py", "script_md5": md5(__file__),
        "stats_module_md5": md5(REPO / "common" / "stats_v01.py"), "SEED": SEED, "B": N_BOOT,
        "cluster": "2 km block_id", "strata": "fold", "block_order": "sorted block_id (= Phase 4 Geometry)",
        "ci": "percentile 95 %, NaN resamples ignored", "level": "row (pooled OOF)", "n_blocks": nb,
        "inputs": {"split_md5": md5(SPLIT), "table_md5": md5(TABLE), "predictions_md5": md5(RUN16 / "predictions.csv.gz"),
                   "date_confound_run": str(DATE), "stats_run": str(STATS)}, "gates": GATES}, indent=1),
        encoding="utf-8")
    print(rec[rec["class"] == "P"].to_string())
    print(rr.to_string())
    print("OUTPUT", out)


if __name__ == "__main__":
    main()
