"""v03 checks (cube exclusion). Run in base_geo or BioScape_SK_202511."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from common import preprocessing as pp  # noqa: E402
from common import config as C  # noqa: E402

results = []


def check(name, ok, detail=""):
    results.append(bool(ok))
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}")


z = np.load(C.path("work_dir") / "cache" / "extract_spectra.npz")
wl, ids, geo = z["wavelengths"], z["geo_ids"], z["geo"]
canon = pp.load_canonical_wavelengths()
check("canonical v03 == v02 bands", np.array_equal(canon, pp.load_canonical_wavelengths(pp.CANONICAL_BANDS_PATH.with_name("canonical_bands_v02.json"))))
t = pd.read_csv(C.path("tables_dir") / "training_table_v03_20261109.csv", low_memory=False)
check("excluded_cube_reason matches file names", all(pp.excluded_cube_reason(f"{s}_L2A_OE_x.nc") for s in pp.EXCLUDED_CUBES)
      and pp.excluded_cube_reason("ang20231022t092801_010_L2A") is None)
ex = t.cube_file.fillna("").map(lambda c: pp.excluded_cube_reason(c) is not None)
check("every row of an excluded cube has status excluded_cube, and only those", ((t.status == pp.STATUS_EXCLUDED_CUBE) == ex).all(),
      f"({int(ex.sum())} rows)")
tt = t.set_index("row_id").loc[ids]
labels = [pp.band_label(w) for w in wl]
Xc, stc, _ = pp.preprocess_spectra(tt[labels].values, wl, canon)
X2, st2, _ = pp.preprocess_spectra(geo, wl, canon)
keep = ~tt.cube_file.map(lambda c: pp.excluded_cube_reason(c) is not None).values
check("preprocess(CSV v03) == preprocess(cube read)", np.array_equal(Xc, X2) and (stc == st2).all())
check("non-excluded rows: table status == recomputed", (tt.status.values[keep] == st2[keep]).all())
check("no ok row exceeds 1.0", X2[(tt.status == pp.STATUS_OK).values].max() <= pp.HIGH_VALUE_MAX)
print(f"\n{sum(results)}/{len(results)} passed")
