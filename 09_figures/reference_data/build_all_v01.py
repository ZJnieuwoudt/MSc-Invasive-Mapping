"""Rebuild every Phase 6 thesis figure (v01) from the run outputs only, then write the md5 manifest.
Run in BioScape_SK_202511:  python build_all_v01.py

Prerequisite runs (already done; outputs pinned in fig6data_v01.py and the figure scripts):
  ../quick_checks/qc_points_v01.py, qc_aerial_index_v01.py (BioScape), qc_mask_v01.py (base_geo), qc_mask_points_v01.py
      -> phase6_quick_v01_20261122_151257
  ../c18/c18_heterogeneity_v01.py (base_geo; scores, then --finalize = thresholds) -> c18_heterogeneity_v01_20261122_154946
  ../c18/c18_analysis_v01.py -> c18_analysis_v01_20261122_170809
  ../c17/c17_candidates_v01.py -> phase6_c17_candidates_v01_20261122_155748 (selection aid)
  ../c19/c19_proposals_v01.py -> phase6_c19_proposals_v01_20261122_171223 (selection aid; areas X1-X8)
"""
import hashlib
import runpy
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))

SCRIPTS = ["fig_R1_sample_map_v02.py", "fig_R2_class_examples_v01.py", "fig_R3_heterogeneity_v01.py",
           "fig_R4_nn_distance_v01.py", "fig_M1_map_excerpts_v01.py"]
ROLES = {"08_reference_data_checks": "computation run (reference-data checks)"}


def manifest():
    files = [(REPO / "common" / "figstyle_v01.py", "style module (Phase 5, reused)"),
             (REPO / "common" / "resample_v01.py", "cell geometry (Phase 3, reused)"),
             (REPO / "common" / "preprocessing.py", "pre-processing (reused)")]
    for sub, role in ROLES.items():
        files += [(p, role) for p in sorted((REPO / sub).glob("*.py"))]
    files += [(HERE / "fig6data_v01.py", "figure data loaders")]
    files += [(HERE / s, "figure script") for s in SCRIPTS] + [(HERE / "build_all_v01.py", "build script")]
    lines = ["path,md5,bytes,role"]
    for p, role in files:
        b = p.read_bytes()
        lines.append(f"{p.relative_to(REPO).as_posix()},{hashlib.md5(b).hexdigest()},{len(b)},{role}")
    out = HERE / "scripts_manifest_v01.csv"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


if __name__ == "__main__":
    for s in SCRIPTS:
        print(f"== {s}", flush=True)
        runpy.run_path(str(HERE / s), run_name="__main__")
    print(f"== manifest: {manifest()}")
