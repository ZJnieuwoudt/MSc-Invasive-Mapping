"""Execute a notebook's code cells headless, in order, in one namespace (no nbclient/papermill needed).

The notebook's own code runs unchanged; RUN_OVERRIDES is injected before the first cell, and the
notebook's config cell applies it. matplotlib uses the Agg backend (plt.show() is a no-op).
Run in BioScape_SK_202511:
    python run_notebook_v01.py <notebook.ipynb> '<json overrides>'
"""
import json
import os
import sys
import time
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import nbformat  # noqa: E402

warnings.filterwarnings("ignore", message=".*FigureCanvasAgg is non-interactive.*")


def main():
    nb_path = Path(sys.argv[1]).resolve()
    overrides = json.loads(sys.argv[2]) if len(sys.argv) > 2 else {}
    os.chdir(nb_path.parent)
    nb = nbformat.read(nb_path, as_version=4)
    ns = {"__name__": "__main__", "RUN_OVERRIDES": overrides}
    t0 = time.time()
    code = [(i, c) for i, c in enumerate(nb.cells) if c.cell_type == "code"]
    for i, cell in code:
        src = "\n".join(l for l in cell.source.splitlines() if not l.lstrip().startswith(("%", "!")))
        t = time.time()
        print(f"\n===== cell {i} =====", flush=True)
        exec(compile(src, f"<{nb_path.name} cell {i}>", "exec"), ns)
        plt.close("all")
        print(f"----- cell {i} done in {time.time() - t:.1f}s", flush=True)
    print(f"\nNOTEBOOK DONE in {(time.time() - t0) / 60:.1f} min; run_dir = {ns.get('run_dir')}")


if __name__ == "__main__":
    main()
