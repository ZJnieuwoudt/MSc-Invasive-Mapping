"""Write <run folder>/pipelines_manifest.csv (variant, config, path, bytes, md5) for a control_15 run.
    python pipelines_manifest_v01.py <run folder>          (BioScape_SK_202511)

The pipelines/*.joblib files are git-ignored (size); the manifest is committed instead so each file kept on
Drive can be verified against the run. variant/config come from the run's own pipelines_check.csv; the file set
on disk must equal the set listed there (asserted). Refuses to overwrite an existing manifest.
"""
import hashlib
import sys
from pathlib import Path

import pandas as pd


def main():
    run = Path(sys.argv[1]).resolve()
    out = run / "pipelines_manifest.csv"
    if out.exists():
        raise FileExistsError(out)
    chk = pd.read_csv(run / "pipelines_check.csv")
    chk["path"] = chk.file.str.replace("\\", "/", regex=False)
    on_disk = {p.relative_to(run).as_posix() for p in (run / "pipelines").rglob("*.joblib")}
    assert on_disk == set(chk.path), (on_disk ^ set(chk.path))
    rows = []
    for r in chk.itertuples():
        b = (run / r.path).read_bytes()
        rows.append({"variant": r.variant, "config": r.config, "path": r.path, "bytes": len(b),
                     "md5": hashlib.md5(b).hexdigest()})
    m = pd.DataFrame(rows)
    m.to_csv(out, index=False, encoding="utf-8")
    print(f"{len(m)} pipelines, {m.bytes.sum() / 1e6:.1f} MB -> {out}")


if __name__ == "__main__":
    main()
