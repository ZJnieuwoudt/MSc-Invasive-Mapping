"""Acquisition date of every cube (from the filename, angYYYYMMDDtHHMMSS_NNN), counts per date,
and the date range per class (training table v02, status == ok). Run in either env."""
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "01_reference_table"))
from common import config as C  # noqa: E402
import build_training_table_v01 as v01  # noqa: E402
import build_training_table_v02 as v02  # noqa: E402

OUT = C.path("work_dir") / "acquisition_dates_v01.csv"
CLASS_ORDER = ["P", "E", "A", "IF", "FB", "RV"]


def acq(name):
    s = name[3:18]                       # YYYYMMDDtHHMMSS
    return pd.Timestamp(f"{s[:4]}-{s[4:6]}-{s[6:8]} {s[9:11]}:{s[11:13]}:{s[13:15]}")


cubes = sorted(p.name for p in v01.CUBE_FOLDER.glob("*.nc"))
c = pd.DataFrame({"cube_file": cubes})
c["scid"] = c.cube_file.str.split("_L2A").str[0]
c["acq_time_utc"] = c.cube_file.map(acq)
c["date"] = c.acq_time_utc.dt.date
c["flight_line"] = c.scid.str[:18]
t = pd.read_csv(v02.OUT_TABLE, usecols=range(19), low_memory=False)
ok = t[t.status == "ok"].merge(c[["cube_file", "date"]], on="cube_file")
c = c.merge(ok.groupby("cube_file").size().rename("ok_rows"), on="cube_file", how="left").fillna({"ok_rows": 0})
c.to_csv(OUT, index=False)

print(f"{len(c)} cubes, {c.flight_line.nunique()} flight lines, {c.date.nunique()} dates, "
      f"{c.date.min()} .. {c.date.max()} (timestamps as in filename, UTC)")
per = c.groupby("date").agg(cubes=("cube_file", "size"), flight_lines=("flight_line", "nunique"), ok_rows=("ok_rows", "sum"))
print(per.astype(int).to_string())
print("\nok rows per date x class:")
print(pd.crosstab(ok.date, ok.class_code).reindex(columns=CLASS_ORDER).to_string())
rng = ok.groupby("class_code").date.agg(["min", "max", "nunique"]).reindex(CLASS_ORDER)
rng.columns = ["first_date", "last_date", "n_dates"]
print("\ndate range per class (ok rows):")
print(rng.to_string())
print(f"\nwrote {OUT.name}")
