"""Split v02 for training_table_v05 (Phase 2a). The split is NOT redrawn.
    python make_split_v02.py > make_split_v02_output.txt

Lineage: split_metadata_v01.json defines a 2 km block -> fold mapping (StratifiedGroupKFold, split_random_state 71,
label-only rule). v02 keeps that mapping. Every v05 row with status 'ok' gets the fold of the 2 km block its
(current) shapefile geometry falls in. Rows with any other status (incl. excluded_sample) are not in the split.
Points moved in the VHR review take the fold of their new block; if a block did not exist in v01 the script
stops (a methodological decision is needed). Asserted: every row that is ok in both v03 and v05 and whose
point did not move keeps its v01 fold.
"""
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from common import preprocessing as pp  # noqa: E402
from common import config as C  # noqa: E402

PARENT = C.path("splits_dir") / "split_metadata_v01.json"
TABLE = C.path("tables_dir") / "training_table_v05_20261118.csv"
OUT_JSON = C.path("splits_dir") / "split_metadata_v02.json"
CLASS_ORDER = ["P", "E", "A", "IF", "FB", "RV"]
CODE = {0: "P", 1: "E", 2: "A", 3: "IF", 4: "FB", 5: "RV"}


def block_ids(df, size):
    bx = np.floor(df.easting / size).astype(np.int64)
    by = np.floor(df.northing / size).astype(np.int64)
    return bx.astype(str) + "_" + by.astype(str)


def counts(rows):
    cls = rows.class_id.map(CODE)
    rc = pd.crosstab(rows.fold, cls).reindex(columns=CLASS_ORDER, fill_value=0)
    first = ~rows.TARGET_FID.duplicated()
    pc = pd.crosstab(rows.fold[first], cls[first]).reindex(columns=CLASS_ORDER, fill_value=0)
    return rc, pc


def balancing(rc, hold, cv):
    fits = {f"cv{k}": [f for f in cv if f != k] for k in cv} | {"final": cv}
    bal = {}
    for name, folds in fits.items():
        n = rc.loc[folds].sum()
        bal[name] = {"train_rows": int(n.sum()), "per_class_before": {c: int(v) for c, v in n.items()},
                     "balanced_per_class": int(n.min()), "balanced_total": int(6 * n.min()), "smallest_class": n.idxmin(),
                     "eval_rows": int(rc.loc[[hold] if name == "final" else [int(name[2:])]].values.sum())}
    return bal


def main():
    pd.set_option("display.width", 200)
    if OUT_JSON.exists():
        raise FileExistsError(f"{OUT_JSON} exists; bump the version instead of overwriting")
    parent = json.loads(PARENT.read_text())
    parent_md5 = hashlib.md5(PARENT.read_bytes()).hexdigest()
    prow = pd.DataFrame(parent["rows"])
    hold, cv, size = parent["holdout_fold"], parent["cv_folds"], parent["grouping"]["block_size_m"]
    b2f = prow.groupby("block_id").fold.unique()
    assert (b2f.str.len() == 1).all(), "a v01 block spans folds"
    b2f = b2f.str[0]
    print(f"{PARENT.name} (md5 {parent_md5[:8]}): {len(prow)} rows, {len(b2f)} blocks with a fold; "
          f"split_random_state {parent['split_random_state']}")

    t = pd.read_csv(TABLE, usecols=["row_id", "TARGET_FID", "scid", "class_id", "class_code", "easting", "northing",
                                    "status", "join_source"], low_memory=False)
    d = t[t.status == pp.STATUS_OK].reset_index(drop=True)
    d["block_id"] = block_ids(d, size).values
    missing = sorted(set(d.block_id) - set(b2f.index))
    if missing:
        print(f"STOP: {len(missing)} block(s) of v05 ok rows have no fold in v01: {missing}")
        print(d[d.block_id.isin(missing)][["row_id", "TARGET_FID", "class_code", "block_id", "join_source"]].to_string())
        print("Nothing written. A decision on these rows is needed.")
        return
    d["fold"] = d.block_id.map(b2f).astype(int)
    d["holdout"] = d.fold == hold

    # lineage checks
    moved_tf = set(t.TARGET_FID[t.join_source == "relookup_v05"])
    m = d.merge(prow[["row_id", "TARGET_FID", "block_id", "fold"]], on="row_id", how="left", suffixes=("", "_v01"))
    keep = m.fold_v01.notna() & ~m.TARGET_FID.isin(moved_tf)
    assert (m.TARGET_FID[m.fold_v01.notna()] == m.TARGET_FID_v01[m.fold_v01.notna()]).all()
    assert (m.block_id[keep] == m.block_id_v01[keep]).all() and (m.fold[keep] == m.fold_v01[keep]).all(), \
        "an unmoved row changed block or fold"
    assert m.fold_v01.notna().sum() + (~m.row_id.isin(prow.row_id)).sum() == len(d)
    assert (d.groupby("TARGET_FID").fold.nunique() == 1).all(), "a point spans folds"
    assert (d.groupby("block_id").fold.nunique() == 1).all(), "a block spans folds"
    print(f"v05 ok rows {len(d)} / points {d.TARGET_FID.nunique()}; rows also in v01 {int(m.fold_v01.notna().sum())}, "
          f"of which unmoved {int(keep.sum())} keep block and fold (asserted)")
    dropped = prow[~prow.row_id.isin(d.row_id)]
    print(f"v01 rows not in v02: {len(dropped)} / points with no row left: "
          f"{len(set(dropped.TARGET_FID) - set(d.TARGET_FID))}")

    mv = m[m.TARGET_FID.isin(moved_tf)]
    print("\nmoved points' rows (v01 -> v02):")
    print(mv.assign(block_v01=mv.block_id_v01.fillna("(no row)"), fold_v01=mv.fold_v01.map(lambda x: "-" if pd.isna(x) else int(x)))
          [["row_id", "TARGET_FID", "scid", "block_v01", "fold_v01", "block_id", "fold"]].to_string(index=False))
    gone = prow[prow.TARGET_FID.isin(moved_tf) & ~prow.row_id.isin(d.row_id)]
    if len(gone):
        print(f"moved-point v01 rows not in v02: {gone[['row_id', 'TARGET_FID', 'scid', 'block_id', 'fold']].to_dict('records')}")

    rc, pc = counts(d)
    rc1, pc1 = counts(prow)
    bal, bal1 = balancing(rc, hold, cv), balancing(rc1, hold, cv)

    pts = d.drop_duplicates("TARGET_FID")
    xy, pf = pts[["easting", "northing"]].values, pts.fold.values
    nn = {}
    for name, te in [("holdout(0) vs folds 1-4", pf == hold)] + [(f"CV fold {k} vs folds 1-4 minus {k}", pf == k) for k in cv]:
        tr = (pf != hold) & ~te if name.startswith("CV") else ~te
        dist, _ = cKDTree(xy[tr]).query(xy[te])
        nn[name] = dict(test_points=int(te.sum()), min_m=round(float(dist.min()), 1), p5_m=round(float(np.percentile(dist, 5)), 1),
                        median_m=round(float(np.median(dist)), 1), pct_lt500=round(float(100 * (dist < 500).mean()), 1))

    meta = {k: v for k, v in parent.items() if k not in ("rows",)}
    meta.update({
        "created": datetime.now().isoformat(timespec="seconds"),
        "script": "Phase_01/Modelling/Splits/make_split_v02.py",
        "table": C.rel(TABLE),
        "table_md5": hashlib.md5(TABLE.read_bytes()).hexdigest(),
        "table_version": "v05",
        "preprocessing_version": pp.PREPROCESSING_VERSION,
        "canonical_bands": str(pp.CANONICAL_BANDS_PATH.relative_to(REPO)),
        "rows_used": "status == 'ok' (excluded_sample rows from the VHR review are not in the split)",
        "derived_from": PARENT.name, "derived_from_md5": parent_md5,
        "lineage_rule": ("block -> fold mapping of split_metadata_v01 kept unchanged (split NOT redrawn; split_random_state "
                         "and its rule are v01's). Each v05 ok row gets the fold of the 2 km block of its shapefile geometry. "
                         "Unmoved rows keep their v01 fold (asserted); points moved in the VHR review take their new block's fold."),
        "grouping": {**parent["grouping"], "n_blocks": int(d.block_id.nunique())},
        "moved_points": mv[["row_id", "TARGET_FID", "scid", "block_id_v01", "fold_v01", "block_id", "fold"]]
        .astype(object).where(mv[["row_id", "TARGET_FID", "scid", "block_id_v01", "fold_v01", "block_id", "fold"]].notna(), None).to_dict("records"),
        "rows_removed_from_parent": int(len(dropped)),
        "counts_rows_fold_x_class": {int(k): {c: int(v) for c, v in r.items()} for k, r in rc.iterrows()},
        "counts_points_fold_x_class": {int(k): {c: int(v) for c, v in r.items()} for k, r in pc.iterrows()},
        "balancing_per_fit": bal,
        "nearest_neighbour_test_to_train": nn,
        "n_rows": int(len(d)), "n_points": int(d.TARGET_FID.nunique()),
        "rows": d[["row_id", "TARGET_FID", "scid", "class_id", "block_id", "fold", "holdout"]].to_dict("records"),
    })
    for k in ("split_random_state_candidates_file", "chosen_scores"):
        meta[k + "_v01"] = meta.pop(k)
    OUT_JSON.write_text(json.dumps(meta, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))

    back = pd.DataFrame(json.loads(OUT_JSON.read_text())["rows"])
    assert len(back) == len(d) and (back.fold.values == d.fold.values).all() and (back.row_id.values == d.row_id.values).all()
    print(f"\nwrote {OUT_JSON.name}: {len(back)} rows, {back.TARGET_FID.nunique()} points, holdout rows {int(back.holdout.sum())}, "
          f"blocks {d.block_id.nunique()}")

    def show(title, a, b):
        a2, b2 = a.copy(), b.copy()
        a2["All"], b2["All"] = a2.sum(1), b2.sum(1)
        a2.loc["All"], b2.loc["All"] = a2.sum(), b2.sum()
        print(f"\n{title} — v02 (fold 0 = holdout):\n{a2.to_string()}\nΔ v02 - v01:\n{(a2 - b2).to_string()}")

    show("rows per fold x class", rc, rc1)
    show("points per fold x class", pc, pc1)
    print("\nper-fit balancing (option C), v02 [v01]:")
    for k in bal:
        b, b1 = bal[k], bal1[k]
        print(f"  {k:<5}: train {b['train_rows']:5d} [{b1['train_rows']:5d}] rows -> {b['balanced_per_class']:4d} "
              f"[{b1['balanced_per_class']:4d}] per class ({b['balanced_total']} [{b1['balanced_total']}] rows; smallest "
              f"{b['smallest_class']} [{b1['smallest_class']}]) | eval {b['eval_rows']} [{b1['eval_rows']}] rows")
    print("\nnearest-neighbour test -> train (v02):")
    print(pd.DataFrame(nn).T.to_string())


if __name__ == "__main__":
    main()
