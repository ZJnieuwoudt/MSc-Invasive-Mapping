"""Task 2c: build the persisted train/holdout/CV split. Every later experiment reads the JSON and
never re-splits. Run in BioScape_SK_202511 (sklearn 1.5.2, the training env).

Design (decided 2026-11-09):
  - rows: training_table_v03, status == ok
  - groups: 2 km square blocks on the shapefile geometry (EPSG:32734, grid origin 0/0);
    all rows of a TARGET_FID share one block
  - StratifiedGroupKFold(5, shuffle=True, random_state=SPLIT_RANDOM_STATE)
  - fold 0 = holdout; folds 1-4 = 4-fold CV
  - SPLIT_RANDOM_STATE chosen by a label-only rule (no model involved) over 0..199:
      1. maximise the smallest per-class row count in any fold
      2. tie-break: minimise the worst |fold class share - overall class share|
      3. tie-break: lowest random_state
  - SEED (42) stays the seed for everything else.
"""
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from scipy.spatial import cKDTree
from sklearn.model_selection import StratifiedGroupKFold

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from common import preprocessing as pp  # noqa: E402
from common import config as C  # noqa: E402

TABLE = C.path("tables_dir") / "training_table_v03_20261109.csv"
OUT_JSON = C.path("splits_dir") / "split_metadata_v01.json"
OUT_CANDIDATES = C.path("splits_dir") / "split_candidates_v01.csv"
BLOCK_SIZE_M = 2000
N_FOLDS = 5
HOLDOUT_FOLD = 0
CANDIDATE_RANDOM_STATES = range(200)
CLASS_ORDER = ["P", "E", "A", "IF", "FB", "RV"]
RULE = ("label-only: over random_state 0..199, maximise the smallest per-class row count in any fold; "
        "tie-break minimise the worst |fold class share - overall share| (percentage points); "
        "then lowest random_state. No model is trained or scored in the selection.")


def block_ids(df, size):
    bx = np.floor(df.easting / size).astype(np.int64)
    by = np.floor(df.northing / size).astype(np.int64)
    return bx.astype(str) + "_" + by.astype(str)


def folds_for(df, groups, rs):
    fold = np.empty(len(df), dtype=int)
    sgkf = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=rs)
    for k, (_, te) in enumerate(sgkf.split(df, df.class_id, groups=groups)):
        fold[te] = k
    return fold


def score(df, fold, overall):
    ct = pd.crosstab(fold, df.class_code)
    dev = (ct.div(ct.sum(1), axis=0) - overall).abs().max().max() * 100
    return int(ct.values.min()), float(dev)


def main():
    for p in (OUT_JSON, OUT_CANDIDATES):
        if p.exists():
            raise FileExistsError(f"{p} exists; bump the version instead of overwriting")
    t = pd.read_csv(TABLE, usecols=range(19), low_memory=False)
    df = t[t.status == pp.STATUS_OK].reset_index(drop=True)
    overall = df.class_code.value_counts(normalize=True)
    block = block_ids(df, BLOCK_SIZE_M)
    groups = pd.factorize(block)[0]
    print(f"{TABLE.name}: ok rows {len(df)}, points {df.TARGET_FID.nunique()}, 2 km blocks {len(np.unique(groups))}")

    cand = []
    for rs in CANDIDATE_RANDOM_STATES:
        mn, dev = score(df, folds_for(df, groups, rs), overall)
        cand.append(dict(random_state=rs, min_class_rows_in_fold=mn, worst_share_dev_pp=dev))
    cand = pd.DataFrame(cand).sort_values(["min_class_rows_in_fold", "worst_share_dev_pp", "random_state"],
                                          ascending=[False, True, True]).reset_index(drop=True)
    cand.to_csv(OUT_CANDIDATES, index=False, float_format="%.3f")
    chosen = cand.iloc[0]
    rs = int(chosen.random_state)
    print("top 5 candidates:\n" + cand.head(5).round(2).to_string(index=False))
    print(f"chosen split random_state = {rs}; SEED 42 for this rule would give: "
          f"{cand[cand.random_state == 42].round(2).to_dict('records')[0]}")

    fold = folds_for(df, groups, rs)
    d = df.assign(block_id=block.values, fold=fold, holdout=fold == HOLDOUT_FOLD)
    # integrity
    assert (d.groupby("TARGET_FID").fold.nunique() == 1).all(), "a point spans folds"
    assert (d.groupby("block_id").fold.nunique() == 1).all(), "a block spans folds"
    assert d.row_id.is_unique and set(d.fold) == set(range(N_FOLDS))

    pts = d.drop_duplicates("TARGET_FID")
    xy = pts[["easting", "northing"]].values
    nn = {}
    for name, te in [("holdout(0) vs folds 1-4", pts.fold.values == HOLDOUT_FOLD)] + \
                    [(f"CV fold {k} vs folds 1-4 minus {k}", pts.fold.values == k) for k in range(1, N_FOLDS)]:
        tr = (pts.fold.values != HOLDOUT_FOLD) & ~te if name.startswith("CV") else ~te
        dist, _ = cKDTree(xy[tr]).query(xy[te])
        nn[name] = dict(test_points=int(te.sum()), min_m=round(float(dist.min()), 1), p5_m=round(float(np.percentile(dist, 5)), 1),
                        median_m=round(float(np.median(dist)), 1), pct_lt500=round(float(100 * (dist < 500).mean()), 1))

    rows_ct = pd.crosstab(d.fold, d.class_code).reindex(columns=CLASS_ORDER)
    pts_ct = pd.crosstab(pts.fold, pts.class_code).reindex(columns=CLASS_ORDER)
    meta = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "script": "Phase_01/Modelling/Splits/make_split_v01.py",
        "table": C.rel(TABLE),
        "table_md5": hashlib.md5(TABLE.read_bytes()).hexdigest(),
        "table_version": "v03",
        "preprocessing_version": pp.PREPROCESSING_VERSION,
        "canonical_bands": str(pp.CANONICAL_BANDS_PATH.relative_to(REPO)),
        "rows_used": "status == 'ok'",
        "grouping": {"type": "square spatial blocks", "block_size_m": BLOCK_SIZE_M, "crs": pp.SAMPLE_CRS,
                     "grid_origin": [0, 0], "coordinates": "shapefile point geometry (easting/northing columns)",
                     "n_blocks": int(d.block_id.nunique())},
        "splitter": f"sklearn.model_selection.StratifiedGroupKFold(n_splits={N_FOLDS}, shuffle=True), "
                    f"y=class_id, groups=block_id, sklearn {sklearn.__version__}",
        "split_random_state": rs,
        "split_random_state_rule": RULE,
        "split_random_state_candidates_file": OUT_CANDIDATES.name,
        "chosen_scores": {"min_class_rows_in_fold": int(chosen.min_class_rows_in_fold),
                          "worst_share_dev_pp": round(float(chosen.worst_share_dev_pp), 2)},
        "SEED": pp.SEED,
        "SEED_note": "SEED is used for every other random step (undersampling, RF, FastICA, Boruta, ...); "
                     "only the fold shuffle uses split_random_state.",
        "holdout_fold": HOLDOUT_FOLD,
        "cv_folds": [k for k in range(N_FOLDS) if k != HOLDOUT_FOLD],
        "design": "fold 0 = holdout (never used for fitting or selection); folds 1-4 = 4-fold CV; "
                  "final models fit on folds 1-4, scored once on fold 0",
        "balancing": "option C: undersample rows per class (SEED) inside every fit only; evaluation sets never resampled",
        "counts_rows_fold_x_class": {int(k): {c: int(v) for c, v in r.items()} for k, r in rows_ct.iterrows()},
        "counts_points_fold_x_class": {int(k): {c: int(v) for c, v in r.items()} for k, r in pts_ct.iterrows()},
        "nearest_neighbour_test_to_train": nn,
        "n_rows": int(len(d)),
        "n_points": int(d.TARGET_FID.nunique()),
        "rows": d[["row_id", "TARGET_FID", "scid", "class_id", "block_id", "fold", "holdout"]].to_dict("records"),
    }
    OUT_JSON.write_text(json.dumps(meta, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))

    # read back and verify
    back = json.loads(OUT_JSON.read_text())
    b = pd.DataFrame(back["rows"])
    assert len(b) == len(d) and (b.fold.values == d.fold.values).all() and b.holdout.sum() == (d.fold == 0).sum()
    print(f"\nwrote {OUT_JSON.name}: {len(b)} rows, {b.TARGET_FID.nunique()} points, holdout rows {int(b.holdout.sum())}")
    print("rows per fold x class:\n" + pd.crosstab(d.fold, d.class_code, margins=True).reindex(columns=CLASS_ORDER + ["All"]).to_string())
    print("points per fold x class:\n" + pd.crosstab(pts.fold, pts.class_code, margins=True).reindex(columns=CLASS_ORDER + ["All"]).to_string())
    print("blocks per fold:", d.groupby("fold").block_id.nunique().to_dict())
    print("nearest-neighbour test -> train:")
    print(pd.DataFrame(nn).T.to_string())


if __name__ == "__main__":
    main()
