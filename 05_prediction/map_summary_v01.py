"""Summary of a resumable map-mode root (run_map_all_v01). Run in BioScape_SK_202511:
    python map_summary_v01.py [<root>]
Writes <root>/map_summary.md, map_summary_cubes.csv (one row per cube: status, seconds, session) and
map_rule_counts_all.csv (all cubes' rule_counts.csv concatenated).
"""
import json
import sys
from pathlib import Path

import pandas as pd


def md(df, index=True):
    """Markdown table without the optional 'tabulate' dependency (not installed; no installs)."""
    d = df.reset_index() if index else df
    cols = [str(c) for c in d.columns]
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    out += ["| " + " | ".join(str(v) for v in row) + " |" for row in d.itertuples(index=False)]
    return "\n".join(out)


def summarise(root, n_usable=None):
    root = Path(root)
    rows, rc = [], []
    for cdir in sorted((root / "cubes").glob("*")):
        d = cdir / "DONE.json"
        if d.exists():
            j = json.loads(d.read_text())
            rows.append({"scid": cdir.name, "status": "done", "seconds": j.get("seconds"), "session": j.get("session"),
                         "n_rasters": j.get("n_rasters")})
            if (cdir / "rule_counts.csv").exists():
                rc.append(pd.read_csv(cdir / "rule_counts.csv"))
        elif (cdir / "FAILED.txt").exists():
            last = (cdir / "FAILED.txt").read_text().strip().splitlines()[-1][:300]
            rows.append({"scid": cdir.name, "status": "failed", "error": last})
        else:
            rows.append({"scid": cdir.name, "status": "incomplete"})
    cubes = pd.DataFrame(rows)
    cubes.to_csv(root / "map_summary_cubes.csv", index=False)
    rca = pd.concat(rc, ignore_index=True) if rc else pd.DataFrame()
    rca.to_csv(root / "map_rule_counts_all.csv", index=False)
    n_done = int((cubes.status == "done").sum()) if len(cubes) else 0
    L = [f"# Map-mode summary ({root})", ""]
    L.append(f"- cubes done: {n_done}" + (f" of {n_usable} usable" if n_usable else ""))
    L.append(f"- failed: {int((cubes.status == 'failed').sum()) if len(cubes) else 0}; "
             f"incomplete: {int((cubes.status == 'incomplete').sum()) if len(cubes) else 0}")
    if n_done:
        s = cubes[cubes.status == "done"].seconds
        L.append(f"- time per cube: median {s.median():.0f} s, min {s.min():.0f}, max {s.max():.0f}; "
                 f"total {s.sum() / 3600:.2f} h")
    sess = sorted((root / "sessions").glob("*.json"))
    for sp in sess:
        j = json.loads(sp.read_text())
        L.append(f"- session {j['stamp']}: done {len(j['done'])}, failed {len(j['failed'])}, already done "
                 f"{len(j['skipped_done'])}, {j.get('minutes')} min, stopped: {j.get('stopped')}, "
                 f"git clean {j['git'].get('working_tree_clean')}, script md5 {j['script_md5'][:8]}")
    if len(rca):
        nat = rca[rca.resolution == "native"]
        cols = [c for c in ["n_cells", "px_ok", "px_void", "px_partial_nodata", "px_neg_rule", "px_high_rule"] if c in nat]
        L += ["", "## Native pixels, all done cubes", "", md(nat[cols].sum().astype(int).to_frame("sum").T, index=False)]
        co = rca[rca.resolution != "native"]
        cc = [c for c in ["n_cells", "cells_valid", "cells_unclassified", "cells_nodata", "cells_valid_at_0.25",
                          "cells_valid_at_0.75"] if c in co]
        L += ["", "## Coarse cells, all done cubes", "", md(co.groupby("resolution")[cc].sum().astype(int))]
        if "identity_native_coarser" in co:
            L.append(f"\nCubes where 10 m = native (native >= 10 m): "
                     f"{int(co[(co.resolution == '10m') & (co.identity_native_coarser == True)].scid.nunique())}")  # noqa: E712
    if (cubes.status == "failed").any() if len(cubes) else False:
        L += ["", "## Failed cubes", "", md(cubes[cubes.status == "failed"][["scid", "error"]], index=False)]
    (root / "map_summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L[:8]))


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import classify_hypercube_v_1_1_1 as ch
    summarise(sys.argv[1] if len(sys.argv) > 1 else ch.OUTPUT_BASE / "map_full")
