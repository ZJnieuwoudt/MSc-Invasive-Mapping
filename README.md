# MSc-IAP_Mapping

Code behind the MSc thesis on mapping invasive alien plants (IAP) and natural vegetation in the Western Cape, South
Africa, with AVIRIS-NG imaging spectroscopy from the BioSCape 2023 campaign.

A 6-class Random Forest classification:

| ID | class |
|---|---|
| 0 | *Pinus* |
| 1 | *Eucalyptus* |
| 2 | *Acacia* |
| 3 | Indigenous Forest |
| 4 | Fynbos |
| 5 | Renosterveld |

The two analysis chapters:
- **Chapter 3** compares spectral representations on the reference samples:
  - Raw (369 bands);
  - PCA, LDA, ICA and MNF;
  - spectral downsampling DS×N;
  - collinearity removal and feature selection (AB FE all);
  - simulated Sentinel-2 and EnMAP bands.
- **Chapter 4** applies the same models to full image cubes at native resolution (1.8–11.6 m) and at 10, 20, 30 and 60 m (area-weighted aggregation). It covers accuracy, statistics, importance, map excerpts, and reference-data checks.

This repository contains only the final code versions that produced the thesis results.

> **The reference data are not public.** The field/reference sample points and every product derived from them are not part of this repository and cannot be shared. Several source maps used to compile them are not ours to redistribute. The derived products are the training tables, splits, trained models and run outputs.
>
> **The pipeline can therefore not be re-run from table v01 onwards without them.** That covers extraction, split, training, prediction, statistics, importance and figures. The code is published so the methods can be read, checked and reused with your own reference data.

## Contents

| folder | what it does | environment |
|---|---|---|
| `common/` | Shared modules (the only place where pre-processing happens), the config loader, and small derived artefacts. See the module list below. | both |
| `01_reference_table/` | Build training table v05: pixel extraction (v01), high-value rule (v02), cube exclusion (v03), VHR review and moved points (v05) | cube-I/O |
| `02_split/` | Spatial 2 km block split (v01) and its v05 version (v02): fold 0 = holdout, folds 1–4 = CV | main |
| `03_sensor_operators/` | Sentinel-2 / EnMAP spectral-response operators (`srf_weights_v01/v02`) and the pooled MNF noise covariance (`mnf_noise_v01`) | cube-I/O |
| `04_training/` | The training notebook `control_16_20261118_v01.ipynb` (all Chapter 3 models), its headless runner, the per-fold Pipeline regeneration, and the Pipeline manifest | main |
| `05_prediction/` | `classify_hypercube_v_1_1_1.py`: points mode (evaluation pixels at every resolution) and map mode (full cubes), the map runner, and consistency checks | main + cube-I/O worker |
| `06_statistics/` | Bootstrap CIs and pairwise tests (Chapter 3 and 4 tables), date confound, MNF denoising evaluation, acquisition dates | main |
| `07_importance/` | Permutation / group importance by wavelength, ICA component structure | main |
| `08_reference_data_checks/` | Reference-data checks: province membership, clusters, nearest-neighbour distances, aerial index, inclusion-mask report, spectral heterogeneity (C18), map-excerpt areas | main / cube-I/O |
| `09_figures/` | Every thesis figure, one script per figure, plus `build_all_v01.py` (and an md5 manifest for the reference-data figures) | main |
| `tests/` | Unit tests: statistics, pre-processing v03, SRF operators | as noted in each file |

**Modules in `common/`:**
- Pre-processing and the canonical band list: `preprocessing.py`, `canonical_bands_v03.json`.
- Aggregation: `resample_v01.py`.
- Feature extraction: `feature_pipeline_v01.py`, `collinearity_v01.py`, `mnf.py`, `mnf_denoise_v01.py`.
- Sensor simulation: `spectral_sensor_v01.py`.
- Statistics: `stats_v01.py`.
- Figure style: `figstyle_v01.py`.
- Config loader: `config.py`.
- Derived artefacts: `srf_*.npz/.json`, `mnf_noise_v01.npz/.json`.

Script and file names keep their version suffix (`_v01`, `v_1_1_1`, …). That is the version recorded in the run metadata of the thesis results.

## Setup

1. **Two Python environments**, because no single environment could both read the cubes and load the models:
   - **Main** (`requirements.txt`): Python 3.12.5, scikit-learn 1.5.2, numpy 2.0.1, pandas 2.2.2. This one runs training, prediction, statistics and figures.
   - **Cube I/O** (`requirements-cube-io.txt`): Python 3.8.19, h5py 3.9.0, numpy 1.24.4. This one reads the netCDF/HDF5 cubes.
     - `classify_hypercube_v_1_1_1.py` starts it as a subprocess, using `cube_io_python` from the config.
   - GDAL Python bindings (only for the colour tables of the classified GeoTIFFs) install with conda: `conda install -c conda-forge gdal=3.9.1`.
   - The original environments were conda (conda-forge) environments. The pip pins above are the versions installed there.
2. **Paths:** copy `config.yaml` to `config.local.yaml` (git-ignored) and fill in your paths.
   - Every script reads its paths and run-folder names through `common/config.py`. No script contains a machine-specific path.
   - The `runs` section names the run folders behind the thesis results. When you re-run a step, point it at your new run folder.
3. Run every script from the repository root or from its own folder. Each script adds the repository root to `sys.path` itself.

## Data you need

| input | source | config key |
|---|---|---|
| AVIRIS-NG L2A orthocorrected surface reflectance cubes (`ang<YYYYMMDD>t<HHMMSS>_<nnn>_L2A_OE_…_RFL_ORT.nc`), BioSCape 2023 | NASA ORNL DAAC (search "BioSCape AVIRIS-NG L2A reflectance" at https://daac.ornl.gov/) | `cubes_dir` |
| Reference sample points (original and VHR-reviewed shapefiles) | **not public** | `sample_points`, `sample_points_vhr` |
| South African administrative boundaries (`zaf_admin1.shp`, …) | public administrative boundary datasets (e.g. OCHA COD-AB via HDX) | `admin_boundaries_dir` |
| AVIRIS-NG flight-line footprints (`quicklooks_merged*.shp`) | derived from the BioSCape quicklooks | `quicklooks_dir` |
| NGI rectified aerial photographs, 0.5 m RGB (figures R2 and M1 only) | National Geo-spatial Information, South Africa; not redistributable | `aerials_dir` |
| Inclusion mask (display layer for figure M1 only) | **not public** | `inclusion_mask` |
| Spectral response sources (only to rebuild `common/srf_*.npz`) | see below | `srf_sources_dir` |

**Spectral response sources:**
- The derived SRF operators are included (`common/srf_s2_v01.*`, `common/srf_enmap_v01.*` (audit only), `common/srf_enmap_v02.*`). The third-party source files are not.
- To rebuild the operators, place the two files below under `srf_sources_dir`:
  - **Sentinel-2:** ESA "Sentinel-2 Spectral Response Functions" COPE-GSEG-EOPG-TN-15-0007, v4.0 (2024-06-04).
    - From https://sentiwiki.copernicus.eu/web/s2-documents.
    - Save as `s2_esa/COPE-GSEG-EOPG-TN-15-0007 - Sentinel-2 Spectral Response Functions 2024 - 4.0.xlsx` (md5 `05a866b9653a4d2bc442df394ea6cc7a`).
  - **EnMAP:** EnMAP-Box `enmapboxprocessing/algorithm/spectralresampling/enmap.csv`.
    - From https://github.com/EnMAP-Box/enmap-box, commit 52e3c989725eaf73cf4739031a03d2e948c1b868.
    - Save as `enmapbox/enmap.csv` (md5 `ef8859915e2a6b52829fdec8daaa096b`).

`common/mnf_noise_v01.npz` is a pooled, label-free noise covariance estimated from the cubes by `03_sensor_operators/mnf_noise_v01.py`. It does not contain reference data.

## Run order

Each step below lists its environment and commands. Fixed constants (`SEED = 42`, split `random_state = 71`, thresholds) are inside the scripts and are recorded in every run's metadata.

**1. Training table** (cube-I/O env, `01_reference_table/`):
```
python build_training_table_v01.py extract
python build_training_table_v01.py finalize
python build_training_table_v02.py
python build_training_table_v03.py
python build_training_table_v05.py
```

**2. Split** (main env, `02_split/`):
```
python make_split_v01.py
python make_split_v02.py
```

**3. Sensor operators and MNF noise** (cube-I/O env, `03_sensor_operators/`). The outputs are already in `common/`.
```
python -I srf_weights_v01.py <test cube folder>
python -I srf_weights_v02.py <test cube folder>
python mnf_noise_v01.py
```

**4. Training** (main env, `04_training/`):
- Run `control_16_20261118_v01.ipynb` in Jupyter, or headless with `python run_notebook_v01.py control_16_20261118_v01.ipynb '{}'`.
- Then:
  ```
  python regen_fold_pipelines_v01.py
  python pipelines_manifest_v01.py <run folder>
  ```

**5. Prediction** (main env; the cube-I/O worker starts automatically, `05_prediction/`):
- Points mode: `python classify_hypercube_v_1_1_1.py --mode points`
- Map mode (resumable): `python run_map_all_v01.py`
- Checks:
  ```
  python map_vs_points_v01.py <points run> <map root>
  python points_full_report_v02.py <points run>
  python map_summary_v01.py
  ```

**6. Statistics** (main env, `06_statistics/`):
```
python mnf_denoise_eval_v01.py
python stats_tests_v01.py
python date_confound_v01.py
python date_confound_ci_v01.py
python acquisition_dates_v01.py
```

**7. Importance** (main env, `07_importance/`):
```
python importance_v01.py
python ica_structure_v01.py
```

**8. Reference-data checks** (`08_reference_data_checks/`; main env unless marked):
```
python qc_points_v01.py <out>
python qc_aerial_index_v01.py <out>
python qc_mask_v01.py <out>          # cube-I/O env
python qc_mask_points_v01.py <out>
python c18_heterogeneity_v01.py --out <c18 run>              # cube-I/O env
python c18_heterogeneity_v01.py --out <c18 run> --finalize   # cube-I/O env
python c18_analysis_v01.py <c18 analysis run>
python c19_proposals_v01.py <out> <area list>
```

**9. Figures** (main env):
```
python 09_figures/ch3_ch4/build_all_v01.py
python 09_figures/reference_data/build_all_v01.py
```

**Tests:** `tests/test_stats_v01.py`, `tests/test_preprocessing_v03.py`, `tests/test_srf_v02.py` (imports `test_srf_v01.py`).

## Which script produces which result

Thesis figure and table numbers refer to the final thesis.

| Thesis | ID | content | script |
|---|---|---|---|
| Figure 3.1 | R1 | Reference points by class with regional insets | `09_figures/reference_data/fig_R1_sample_map_v02.py` |
| Tables 3.1–3.3 | R1a–c | Points and rows per class, per area, per acquisition date | `fig_R1_sample_map_v02.py` (computes the tables; writes the files `tab_R1a/b/c_*.csv` and `tab_R1_tables_v01.md` when `WRITE_TABLES = True`); date table also `06_statistics/acquisition_dates_v01.py` |
| Figure 3.4 | R4 | Nearest-neighbour distance from evaluation to training points | `fig_R4_nn_distance_v01.py` (data: `qc_points_v01.py`) |
| Figure 3.5, Appendix Figure A.1 | R2 | Typical and difficult example points per class on aerial photos (3.5: Pinus, Eucalyptus, Acacia; A.1: Indigenous Forest, Fynbos, Renosterveld) | `fig_R2_class_examples_v01.py` |
| Figure 3.6, Table 3.4 | B1 | Accuracy of the six representations | `fig_B1_*_v01.py`; table: `06_statistics/stats_tests_v01.py` |
| Figure 3.7, Tables 3.5–3.6 | B5 | Confusion matrices; per-class recall and precision | `fig_B5_*_v01.py`; tables: `stats_tests_v01.py` |
| Figure 3.8, Table 3.7 | B2 | Spectral downsampling | `fig_B2_*_v01.py`; table: `stats_tests_v01.py` |
| Figure 3.9, Table 3.8 | B3 | Simulated Sentinel-2 and EnMAP band sets | `fig_B3_*_v01.py`; table: `stats_tests_v01.py` |
| Figure 3.10 | B4 | Collinearity reduction and feature selection | `fig_B4_*_v01.py` |
| Figure 3.11 | A1 | Importance by wavelength | `fig_A1_importance_wavelength_v01.py` (data: `07_importance/importance_v01.py`) |
| Figure 3.12 | A4 | Class mean spectra | `fig_A4_class_spectra_v01.py` |
| Figure 3.13 | A2 | Component spectral footprints (structure correlations) | `fig_A2_component_spectra_v01.py` (data: `ica_structure_v01.py`, training run) |
| Figure 3.14 | A3 | FE all feature importance by source | `fig_A3_fe_all_importance_v01.py` |
| Figure 4.1 | C5 | Native pixel size of the reference rows | `fig_C5_*_v01.py` |
| Figure 4.2, Appendix Table B.1 | C1 | Balanced accuracy against pixel size | `fig_C1_*_v02.py`; table: `stats_tests_v01.py` |
| Figure 4.3 | C3 | Per-class recall against pixel size | `fig_C3_*_v01.py` |
| Figure 4.4 | R3 | Spectral heterogeneity and accuracy by heterogeneity | `fig_R3_heterogeneity_v01.py` (data: `08_reference_data_checks/c18_*`) |
| Figure 4.5 | C2 | Simulated sensors at their own pixel size | `fig_C2_*_v01.py` |
| Figure 4.6 | C4 | MNF denoising | `fig_C4_*_v01.py` (data: `mnf_denoise_eval_v01.py`) |
| Figures 4.7–4.9, Appendix Figures B.1–B.2 | M1 | Map excerpts X1, X2, X3 (Chapter 4) and X4, X5 (Appendix B) | `fig_M1_map_excerpts_v02.py` (areas: `c19_proposals_v01.py`; proposal IDs X1, X3, X4, X5, X6 are shown as X1–X5) |
| Appendix Figure A.2 | A2b | Raw component coefficients | `fig_A2_component_spectra_v01.py` |
| Appendix Figure A.3 | D1 | Acquisition-date confound | `fig_D1_date_confound_v01.py` (data: `date_confound_v01.py`, `date_confound_ci_v01.py`) |

Figures 1.1, 1.2, 2.1, 2.2, 3.2 and 3.3 are maps and explanatory diagrams drawn separately; they are not produced by this code.

**Manual selection, stated here for transparency:**
- The per-class example points (R2) and the map-excerpt areas (M1) were chosen by the author from candidate lists, inside the area covered by the aerial photographs.
- The chosen IDs are fixed in the scripts (`CHOICES` in `fig_R2_class_examples_v01.py`; the area list passed to `c19_proposals_v01.py`).
- The helper scripts that listed the candidates are not included.

## Provenance notes

- The run metadata written by the scripts records each script's path in the original development repository, for example `"script": "Pipeline_continuity_tests/Phase4/stats_tests_v01.py"`. Those strings were left unchanged on purpose: they match the metadata of the thesis runs.
- In this copy, the only changes from the thesis code are:
  - paths are read from the config;
  - folders are reorganised;
  - metadata paths outside the repository are written by `common.config.rel`;
  - outputs and caches go to `work_dir`;
  - notebook outputs are stripped.

  No computation was changed.
- Docstrings mention internal reports (`PHASE*_REPORT.md`) and earlier script versions. Those are not included.

## Licence

The code is released under the MIT License (see `LICENSE`). The licence covers the code and the small derived artefacts in `common/`, but not the input datasets:
- The reference data (sample points, training tables, splits) and other input datasets are not covered by it and are not distributed here.
- The AVIRIS-NG cubes and the third-party spectral response files remain under their providers' terms.
