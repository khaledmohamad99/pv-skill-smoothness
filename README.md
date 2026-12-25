# Field smoothness and residual advantage of an AI weather model for solar power: code for the paper

Code for: K. M. Abdel Aziz, T. Medhat, M. Y. Shams, M. Elseddik, "Separating Field Smoothness from Residual Advantage in an Operational AI Weather Model for Day-Ahead Photovoltaic Power Forecasting".

- Code archive: https://doi.org/10.5281/zenodo.25600820
- Dataset: https://doi.org/10.5281/zenodo.25600930

The study tests an operational AI weather model (ECMWF AIFS) against physics weather models (ECMWF IFS, NOAA GFS) for day-ahead solar power at 87 Australian solar farms, December 2025 to November 2026.

## Quick start: check the numbers of the paper

No download and no training are needed.

```
pip install numpy pandas scipy
python reproduce_from_dataset.py
```

This reads the files in `data/` (298,000 hours, 48 forecasts; pandas opens them directly) and recomputes Tables 5, 6, 7, 8, 9, 10, B13 and B16 with their 95% intervals. It takes less than a minute. Results are printed and saved in `reproduced/`.

To redraw the figures:

```
pip install matplotlib
python figures/fig1_workflow.py        # and the other files in figures/
```

Pictures are written to `figures/output/`. Fig. 2 and the farm dots of Fig. 3 need the farm coordinates (see "Farm coordinates").

## Refit the main comparison from the public dataset

```
pip install lightgbm
python train_from_dataset.py path/to/solar_fleet_dataset_v2.csv.gz
```

This trains LightGBM on `solar_fleet_dataset_v2.csv.gz` (dataset record, https://doi.org/10.5281/zenodo.25600930) and takes about 8 minutes on two cores. Our run gave 15.59 (GFS), 14.74 (IFS, one run), 14.07 (IFS, mean of 51 runs) and 14.26 (AIFS). Table 5 has 15.57, 14.74, 14.07 and 14.25; the dataset is rounded, so the second decimal can differ.

## Full pipeline from the original providers

Set the working folder and run the scripts of `src/` in the order of their numbers:

```
pip install -r requirements.txt
export SOLAR_WORK=/path/to/work        # Windows: set SOLAR_WORK=C:\path\to\work
python src/03_build_features.py
```

| File | What it does |
|---|---|
| `src/01_download_australia.py` | Download steps for farm output, operator forecast and weather  |
| `src/02_download_wide_areas.py` | Wider weather areas (up to 25 x 25 cells) and roughness of the fields |
| `src/03_build_features.py` | Farm selection, target and all features |
| `src/03b_area_features.py` | Averages over 3 x 3 and 7 x 7 cells as extra features |
| `src/04_weather_comparison.py` | Controlled comparison of the weather models (Table 5, B1, B2) |
| `src/05_smoothness_one_day.py` | Smoothness test one day ahead (Table B3) |
| `src/06_smoothness_two_days.py` | Smoothness test two days ahead (Table B3) |
| `src/07_smoothness_wide_areas.py` | Areas from 9 x 9 to 25 x 25 cells (Table B3) |
| `src/08_smoothness_adapted_calibration.py` | Smoothness test with monthly refits and a version flag (Table 6) |
| `src/09_smoothness_share.py` | Share recovered by smoothing, 7 x 7 and 9 x 9 cells |
| `src/10_validation_window.py` | Weather comparison on October and November 2025 |
| `src/11_lightgbm_and_references.py` | LightGBM with all sources, ridge, persistence, physical model, unseen farms (Tables 8, B14) |
| `src/12_tune_and_train_networks.py` | Settings and training of the trust-gate network, CNN-LSTM, TiDE and Transformer (Table 8) |
| `src/13_single_source_networks.py` | Trust-gate network with one weather source (Table B10) |
| `src/14_ablation.py` | Ablation of the trust-gate network (Tables B7, B8) |
| `src/15_usual_setup.py` | CNN-LSTM, TiDE and Transformer with one physics run (Table 8) |
| `src/16_cross_unet_run.py` | Cross-Unet: settings and rolling test (Table B17, Appendix B.8) |
| `src/17_chronos.py` | Chronos-2 without training |
| `src/18_check_before_test_year_networks.py` | The five models on October and November 2025, networks (Table B9) |
| `src/18b_check_before_test_year_table.py` | The five models on October and November 2025, LightGBM and Table B9 |
| `src/19_britain_and_egypt.py` | Great Britain and Egypt (Table B15) |
| `src/20_britain_and_egypt_areas.py` | Great Britain and Egypt, area averages (Table B15) |
| `src/21_same_months_two_years.py` | The same months in 2025 and 2026 (Table B12) |
| `src/22_model_update.py` | Weather-model update: first test |
| `src/23_model_update_all_sources.py` | Weather-model update: remedies (Table 9) |
| `src/24_all_tables.py` | All tables and tests; writes final.pkl |
| `src/24b_export_dataset.py` | Writes the public dataset and the file with all test forecasts |
| `src/25_figure_data.py` | Fields of one typical day and one typical farm week for Figs. 1, 3 and 6 |
| `src/26_smoothness_learned_filter.py` | Stronger smoothing reference: one IFS run averaged over ten areas at once; AIFS as control (Tables 6, 7) |
| `src/27_spectra.py` | Power spectra and roughness of the fields, also for the averaged run (Table B4, Fig. B1) |
| `src/28_leakage_test.py` | Leakage test: replaces everything after the issue time by noise and checks that no input changes |
| `src/29_additional_tables.py` | Smoothing references, seasons, error parts, lag and block length, periods, negative controls (Tables 6, 7, B5, B6, B11, B13, B16) |
| `src/30_flag_controls.py` | Negative controls of the version flag: GFS and false dates (Table B13) |
| `src/feat.py` | Shared: weather loading, solar geometry, physical PV model |
| `src/nets.py` | Shared: the four networks and the trainer |
| `src/netdata.py` | Shared: input tensors and rolling test for the networks |
| `src/ana.py` | Shared: loads the forecasts; bootstrap, Diebold-Mariano, model confidence set |
| `src/nat.py` | Shared: national comparison with level correction |
| `src/cross.py` | Shared: data handling and training loop for Cross-Unet |
| `src/ext.py` | Shared: earlier version of the Great Britain and Egypt test, kept for reference |

Notes:

- `01_download_australia.py` and `02_download_wide_areas.py` are the download steps as they ran, in blocks. They need several GB of disk space, `unzip` and `mawk`, and should be run block by block. They were not re-run as one script.
- Run order at the end: 26, 27, 30, then 24b, which calls 29 and 24.
- Seeds and leaf settings differ in four supporting tests: 22 and 23 use one seed; 21 and 30 use two seeds; 21 uses at least 300 samples per leaf; 19 and 20 use 31 leaves and at least 200 samples per leaf.
- The clear-sky ratio is limited to 1.3 as a model input and to 1.15 in the PV model (`poa` in `src/feat.py`).
- Steps 03, 03b, 08 (two days ahead), 18b, 24, 24b and 26 to 29 were re-run from this package. The features were identical to those used in the paper. The training scripts skip models whose outputs are already in the working folder.
- The networks (12 to 15) take several hours on two processor cores. Cross-Unet (16) takes longer.
- LightGBM and PyTorch can give slightly different results on another machine.

## Farm coordinates

Coordinates come from Open Electricity (The Superpower Institute), https://openelectricity.org.au/, under CC BY-NC 4.0. They are not redistributed here. Save the facility list of Open Electricity as `fac.json` in the working folder; `01_download_australia.py` builds the farm table from it.

## Cross-Unet

The network belongs to its authors (Zhang et al. 2026, https://doi.org/10.1038/s41467-026-73817-3) and is not included. Take `models/Cross_Unet.py`, `layers/CrossUentattn.py` and `layers/CrossUnet_EncDec.py` from https://github.com/ZjuMachine/PV-power (Apache 2.0) and place them in `src/xunet/` with the same subfolders. `src/xunet/utils/masking.py` is our own stand-in for classes that the model imports but does not use. The data handling and training loop in `src/cross.py` are ours.

## Data sources

| Data | Link | Licence |
|---|---|---|
| AEMO NEMWEB | https://www.nemweb.com.au/ | AEMO copyright permissions, attribution needed |
| Open Electricity | https://openelectricity.org.au/ | CC BY-NC 4.0 |
| NOAA GFS, ECMWF IFS ENS, AIFS Single, AIFS ENS | https://dynamical.org/catalog/ | see each model page |
| PV_Live, Sheffield Solar | https://www.solar.sheffield.ac.uk/pvlive/ | CC BY 4.0 |
| NASA POWER | https://power.larc.nasa.gov/ | open data |
| World map outline (Natural Earth, world-atlas) | https://github.com/topojson/world-atlas | public domain data, ISC packaging |

## Folders

- `data/`: `test_forecasts.csv.xz` (main forecasts), `filter_forecasts.csv.xz` (learned filter, sky class and region, same rows), `update_forecasts.csv.xz` (June to November 2026: remedies and negative controls), `national_hourly.csv`
- `results/`: result tables as CSV and `final.pkl`, which the figure scripts read
- `figures/`: one script for each figure
- `src/`: the full pipeline

Python 3.13 with the versions in `requirements.txt` was used.

## Licence

Code: MIT (see `LICENSE`). Files in `data/` and `results/`: CC BY 4.0, with attribution to the providers above.

## Changes in version 1.1.0

- New scripts 26 to 30 and two new data files.
- The version flag for two-day-ahead forecasts starts on 15 May 2026, the first target day with input from the new model versions (before: 14 May). The largest change in Table 6 is 0.1 points.
- Sky classes are formed with the forecast and no longer with the observed output.
- The physical PV model is labelled with its weather source, the mean of 51 IFS runs.
- The quick-start script covers more tables. Table numbers follow the revised paper.
