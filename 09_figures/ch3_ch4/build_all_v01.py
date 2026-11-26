"""Rebuild every Phase 5 thesis figure (v01) and the QGIS class-palette style, from the run outputs only.
Run in BioScape_SK_202511:  python build_all_v01.py
Prerequisite (already run, outputs pinned in figdata_v01): ../importance_v01.py, ../ica_structure_v01.py."""
import runpy
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import figdata_v01 as D  # noqa: E402
from common import figstyle_v01 as S  # noqa: E402

SCRIPTS = ["fig_A1_importance_wavelength_v01.py", "fig_A2_component_spectra_v01.py", "fig_A3_fe_all_importance_v01.py",
           "fig_A4_class_spectra_v01.py", "fig_B1_representations_v01.py", "fig_B2_downsampling_v01.py",
           "fig_B3_sensors_v01.py", "fig_B4_ablation_v01.py", "fig_B5_confusion_v01.py", "fig_C1_resolution_v02.py",
           "fig_C2_sensors_natural_v01.py", "fig_C3_class_recall_resolution_v01.py", "fig_C4_mnf_denoise_v01.py",
           "fig_C5_native_pixel_size_v01.py", "fig_D1_date_confound_v01.py"]

if __name__ == "__main__":
    for s in SCRIPTS:
        print(f"== {s}", flush=True)
        runpy.run_path(str(HERE / s), run_name="__main__")
    qml = S.write_qgis_qml(D.FIG_ROOT / "class_palette_v01.qml")
    print(f"== QGIS style: {qml}")
