# LP-CPD: calibrated alarms for online multivariate change-point detection

Code and raw results for the paper *Calibrated Alarms for Streaming Change-Point Detection with Block-Maximum
Conformal Thresholds and Adaptive Multi-Channel Statistics* (M. Gupta and P. Kumar, under review).
Every number in the paper is produced by the scripts below from the raw result files in `results/`; tables and
figures are generated, never typed.

## Layout

| Path | Content |
|---|---|
| `lpcpd2.py` | LP-CPD: channels `sw`, `mean`, `scale`, `dep`; robust scaling with resolution floor; block-maximum conformal thresholds at level alpha/K per channel; CUSUM localisation |
| `lpcpd.py` | first version (dense + sparse channels), conformal threshold and localisation helpers reused by `lpcpd2.py` |
| `baselines.py` | NEWMA, MMD scan, PCA T²/SPE, MEWMA as per-step scores; conformal, per-step-quantile and classic threshold rules |
| `stage6_bocpd.py` | BOCPD (diagonal Normal–Gamma, truncated run length) |
| `stage6_offline.py` | KCP (RBF and linear kernels) as an offline reference |
| `icm.py`, `ae.py` | inductive conformal martingale and convolutional autoencoder baselines |
| `data.py`, `fetch_data.py`, `gen.py` | real-data loaders (parsed as data only), download of TEP and SKAB, synthetic noise |
| `THEORY.md` | working notes with the derivations and numerical checks behind the guarantees in Section 3.5 of the paper |
| `results/` | raw result files (JSON) and summary tables (TXT) |
| `figures/` | generated figures (PDF and PNG) |

## External inputs (not included)

The scripts expect two sibling folders next to this one.

- `../SWCPD_Code`: the code of the SWCPD authors, used as a baseline and for their F1 and covering functions.
  It has no licence, so it is not redistributed here. Obtain it from the SWCPD authors' published repository.
- `../datasets`: `har/UCI HAR Dataset` (UCI HAR), `hasc/has2023_master.csv.zip` (HASC-2023 challenge master file),
  `skab/data` and `tep/` (`fetch_data.py` downloads these two).

## Environment

Python 3.12 with numpy, scipy, pandas, scikit-learn, ruptures, matplotlib and PyTorch (for SWCPD and the
autoencoder on GPU). Process pools must run with single-threaded BLAS, otherwise OpenBLAS threads oversubscribe
the CPU:

```powershell
$env:OPENBLAS_NUM_THREADS = "1"; $env:OMP_NUM_THREADS = "1"; $env:MKL_NUM_THREADS = "1"
```

## From scripts to results

| Result | Script (run from this folder) | Result file |
|---|---|---|
| SWCPD's realised level on synthetic data | `stage1_null_fa.py` | `results/stage1_null_fa.json` |
| Threshold rules on one statistic, calibration-conditional Beta law | `stage7_calib_ablation.py`, `theory_checks.py v1` | `results/stage7_calib.json` |
| Simulated-null threshold rules | `stage7b_sim.py 200` | `results/stage7b_sim.json` |
| False alarms on real change-free streams | `stage9_bench.py skabfree`, `stage9_bench.py tep`, `fa_validity.py --json results/fa_validity.json` | `results/bench_skabfree_*.json`, `results/fa_validity.json` |
| Hazard of the first false alarm | `theory_checks2.py v3` | `results/theory_v3.json` |
| AR dependence stress test | `theory_checks2.py v4` | `results/theory_v4.json` |
| Adaptivity of the union | `theory_checks2.py v2` | `results/theory_v2.json` |
| LP-CPD on HAR and HASC (leave-one-subject-out calibration) | `stage4b.py {har,hasc} [dep]` with `RES_FLOOR=1` | `results/stage4b_*_rf.json` |
| SWCPD grid on HAR and HASC | `stage4_swcpd_grid.py {har,hasc}` | `results/swcpd_grid_*.json` |
| Online baselines on every dataset | `stage9_bench.py {har,hasc,skab,tep}` | `results/bench_*.json` |
| Inductive conformal martingale baseline | `stage9_icm.py {har,hasc,skab,skabfree,tep}` | `results/bench_*_icm.json` |
| Convolutional autoencoder baseline (GPU) | `stage9_ae.py {har,hasc,skab,skabfree,tep}` | `results/bench_*_ae.json` |
| SWCPD on HASC, extra q values | 16 shards of `stage4_swcpd_grid.py hasc 0.01 0.075 0.1 0.3 0.5` with `HASC_SERIES=250` | `results/e3/swcpd_grid_hasc_s*of16.json` |
| Seed variation of LP-CPD | the stage scripts above with seeds 1–4 | `results/seed{1-4}/`, `results/seed_variation.json` |
| KCP offline reference | `stage6_offline.py {har,hasc}` | `results/offline_*.json` |
| Nested selection, paired tests and ranks | `nested_bench.py {har,hasc,skab} --lpvar lp-rf --json results/nested_bench_{ds}_lprf.json` | `results/nested_bench_*_lprf.json` |
| TEP delays at a matched level | `tep_eval.py --json` | `results/tep_eval.json` |
| Runtime per step | `stage8_runtime.py --json results/runtime.json` (single process, single-threaded BLAS) | `results/runtime.json` |
| All tables / all figures | `make_tables.py` / `make_figures.py` | `paper/tables/*.tex` / `figures/*` |

Checks of the implementation: `test_equivalence.py`, `test_v2.py`, `test_baselines.py`.

## Licence

The code in this repository is released under the MIT License (see `LICENSE`). The licence does not cover the
SWCPD authors' code or the datasets, which keep their own terms.

## Citation

If you use this code, please cite the paper (reference to be added on publication) and the SWCPD paper it extends.
