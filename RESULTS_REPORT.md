# LP-CPD: results report (status 2026-12-25, all experiments complete)

Online multivariate change-point detection with block-maximum conformal calibration, extending SWCPD (Jacob et al., TMLR 2026).
Every number below comes from a file in `results/`; the paper's tables and figures are generated from the same files by
`make_tables.py` and `make_figures.py` (see `README.md` for the mapping).

All runs are complete; the paper has no remaining placeholders. The last run, `stage7b_sim.py 200` (simulated-null
threshold rules), took 8426 s on 23 workers and finished 2026-12-25 02:10.

**Correction (presubmission audit, 2026-12-25).** False alarms on the real change-free streams (`fa_validity.py`) and on
TEP (`tep_eval.py`) are now counted after a burn-in of 80 steps per stream piece, common to every method. Before, each
detector's warm-up steps were in the denominator and BOCPD's start-up alarm at t = 0 was counted on each of TEP's 22
pieces. Changed values: LP-CPD TEP block rate 0.018 → 0.024 (SKAB unchanged at 0.046); SWCPD q = 0.05 0.220/0.065 →
0.222/0.077; PCA classic TEP 0.128 → 0.127; BOCPD classic 0.016/0.104 → 0.015/0.090; TEP false alarms per 1000 normal
samples at α = 0.05: LP-CPD 6.25 → 8.59 (now equal to NEWMA, MEWMA and MMD; PCA 5.47, BOCPD 1.17); own rules PCA
44.4 → 42.6, SWCPD 86.3 → 89.8. Delays are unchanged. The originals are in
`25-12-2026 Elsevier PR/presubmission/original_snapshot/lpcpd_research_backup/`. The conference draft `paper/main.tex`
still quotes the old values in its text.

## 1. Method in one paragraph

LP-CPD scales each window robustly (IQR with a resolution floor for quantised sensors), computes four channel statistics
(`sw` trimmed sliced Wasserstein; split-sample sparse `mean`, `scale` and `dep`), and gives each channel its own threshold:
the r-th largest of m change-free calibration block maxima, r = ⌊(m+1)α/K⌋. An alarm is raised when any channel exceeds
its threshold; a robust CUSUM split inside the alarming window localises the change.

## 2. Calibration (RQ1)

| check | result | file |
|---|---|---|
| SWCPD's own rule, synthetic (share of steps above threshold, q = 0.05) | 0.000–0.071 depending on d and noise | stage 1 |
| SWCPD's own rule, real change-free streams (block rate, B = 5, burn-in 80) | 0.222 (SKAB), 0.077 (TEP) | `fa_validity.json` |
| Same `sw` statistic, three rules (12 cells, 200 seeds) | Gamma per step 0.46–0.60; Gamma on block maxima 0.061–0.070; **conformal 0.038–0.045** | `stage7_calib.json` |
| Same order statistic on block maxima simulated from a fitted null (12 cells, 200 seeds) | i.i.d. Gaussian fit: 0.038–0.043 on Gaussian data, 0.36–1.00 under t₃, 0.46–1.00 under AR(0.3), ≥ 0.998 under AR(0.7). Gaussian AR(1) fit: 0.036–0.042 under Gaussian and AR noise, 0.36–1.00 under t₃. Conformal on real blocks in the same run: 0.038–0.045 (reproduces stage 7) | `stage7b_sim.json` |
| Beta(2, 49) law of the conditional rate (Thm 2) | 26–34 % of draws above α vs 26.8 % predicted; χ² rejects 2/12 at 0.05, 0/12 after Holm | `tab_v1` |
| Exact hazard r/(m+t) (Prop 2), 1000 draws | inside the 95 % interval in every bin; P(T ≤ 20) 0.616 vs 0.623 exact | `theory_v3.json` |
| AR(φ) dependence up to φ = 0.99 (Thm 3(ii)) | single channel 0.048–0.051 (exchangeable value 0.050); union ≤ 0.031 (bound 0.030); gaps change nothing | `theory_v4.json` |
| LP-CPD on real change-free streams, α = 0.05 | **0.046 (SKAB), 0.024 (TEP)**; max over configurations 0.062 / 0.051 | `fa_validity.json` |
| Same conformal rule on baselines | calibrates NEWMA and BOCPD; MMD 0.053 on SKAB; fails for PCA and MEWMA on SKAB (0.180, reference drift) | `fa_validity.json` |
| Baselines' own rules | PCA 99 % limits 0.180 / 0.127; BOCPD posterior > 0.5: 0.015 / 0.090 | `fa_validity.json` |

## 3. Adaptivity of the union (RQ2, `theory_v2.json`, d = 20, w = 100, 200 streams per cell)

- At the largest size of each change type, the worst single-channel detection rate is 0.10 (`sw`), 0.05 (`mean`),
  0.04 (`scale`) and 0.05 (`dep`); the four-channel union detects at least 81 % of every type.
- Average over 16 cells: union 0.44, `sw` alone 0.34, oracle (best channel per type, chosen with hindsight) 0.52.
- Largest loss against the oracle: 0.22 (dense shift 0.3: 0.69 vs 0.91), as Theorem 4's log K term predicts.
- Pre-change false alarm in 901 steps: union 0.28, single channels 0.32–0.36.

## 4. Real benchmarks (RQ3): nested leave-one-subject-out selection, all methods

F1 / covering / false positives per series; Holm-corrected Wilcoxon tests over all comparisons on a dataset.

| method | HAR (30) | HASC (250) | SKAB (33) |
|---|---|---|---|
| **LP-CPD** | **0.817** / 0.794 / 1.07 | 0.580 / 0.626 / 0.92 | 0.596 / 0.621 / 2.64 |
| BOCPD | 0.802 / 0.798 / 1.53 | 0.482 / 0.443 / 0.04 | **0.633 / 0.632 / 2.09** |
| MMD scan | 0.780 / 0.762 / 1.37 | **0.588 / 0.696** / 3.06 | 0.611 / 0.573 / 2.45 |
| SWCPD (+ our localisation) | 0.768 / 0.788 / 3.23 | 0.526 / 0.579 / 2.09 | 0.455 / 0.537 / 3.15 |
| NEWMA | 0.528 / 0.424 / 0.73 | 0.551 / 0.609 / 1.30 | 0.546 / 0.588 / 2.64 |
| PCA T²/SPE | 0.638 / 0.603 / 2.67 | 0.489 / 0.450 / 0.27 | 0.462 / 0.387 / 6.55 |
| MEWMA | 0.551 / 0.449 / 1.77 | 0.489 / 0.445 / 0.28 | 0.437 / 0.404 / 8.06 |
| KCP-rbf (offline) | 0.883 / 0.848 / 1.47 | 0.646 / 0.752 / 2.68 | 0.644 / 0.683 / 0.85 |
| KCP-linear (offline) | 0.855 / 0.787 / 0.47 | 0.594 / 0.711 / 2.43 | 0.660 / 0.673 / 1.03 |

Friedman average F1 rank among the seven online methods (Nemenyi CD at 0.05):

- HAR: **LP-CPD 2.35**, BOCPD 2.63, MMD 2.82, SWCPD 3.07, PCA 4.92, MEWMA 6.03, NEWMA 6.18 (CD 1.64).
- HASC: MMD 3.52, **LP-CPD 3.62**, NEWMA 3.94, SWCPD 4.10, PCA 4.22, MEWMA 4.23, BOCPD 4.36 (CD 0.57).
- SKAB: BOCPD 2.77, MMD 2.92, **LP-CPD 3.11**, NEWMA 3.76, PCA 4.98, MEWMA 5.20, SWCPD 5.26 (CD 1.57).

Key comparisons:

- HAR: LP-CPD is not significantly different from BOCPD or MMD; it makes a third of SWCPD's false positives
  (Holm p = 1.7e-4) at similar F1 and covering, and beats PCA, MEWMA and NEWMA on F1 and covering.
- HASC: MMD's F1 is not significantly different (−0.008, Holm p = 1); MMD covers better (+0.070, Holm p = 4e-6)
  but makes 3.3× the false positives. LP-CPD beats SWCPD on all three metrics (F1 +0.053, Holm p = 0.0013).
- SKAB: BOCPD is best on all three metrics, not significantly different from LP-CPD; LP-CPD beats SWCPD on F1
  (+0.142, Holm p = 0.017).
- The offline KCP reference has higher F1 than every online method on all three datasets.

TEP (`tab_tep`, conformal rule at α = 0.05 for every detector; false alarms counted after an 80-sample burn-in per
run, 2,560 normal samples): LP-CPD detects 21/21 faults with 8.59 false alarms per 1000 normal samples (NEWMA, MEWMA
and MMD also 8.59; PCA 5.47; BOCPD 1.17), median delay 35; NEWMA 12, PCA 14, MEWMA 17, MMD 17.5, BOCPD 59 (17/21
detected). With their own rules PCA (median 9) and SWCPD (median 4) are fastest but raise 42.6 and 89.8 false alarms
per 1000 normal samples.

## 5. Calibration budget, resolution floor and cost (RQ4)

- **Budget.** LP-CPD needs ⌈K/α⌉ − 1 change-free blocks of w + B samples. On HAR (median segment 26 steps) w = 40 leaves
  too few blocks in some folds (`log_sens_har_w40.txt`), and the detector refuses to run.
- **Resolution floor.** SKAB: without it 0.567 / 0.551 / 3.85, with it 0.596 / 0.621 / 2.64 (removes the significant
  covering and FP gaps to BOCPD). HAR: never binds. HASC: changes 33 of 7,000 runs and no nested result.
- **Runtime** (`runtime.json`, one CPU thread, Core Ultra 9 285, online one window per call): LP-CPD 0.32–0.57 ms per step
  on HAR and 0.56–0.86 ms on HASC; the authors' SWCPD code with its own settings (L = 5000 / 500) 6.7 and 13.8 ms on CPU,
  7.9 and 15.2 ms on the GPU. (Corrected 26-12-2026: HASC is sampled at 50 Hz, i.e. every 20 ms, so SWCPD does not
  exceed its sampling interval; the earlier "10 ms" claim was wrong.)
- **Window sensitivity** (`stage4b_*_sens_*.json`): HASC is stable for w ≥ 500; HAR is best at w = 20.

## 6. Honest assessment

**Strong**
- The calibration story is complete and checked from several sides: finite-sample theorems, exact hazard and Beta law
  verified numerically, robustness to strong dependence, and direct validity on two real change-free streams where the
  classical rules fail.
- The calibration is a wrapper: it calibrated NEWMA, BOCPD and (nearly) MMD as well.
- The union of channels removes the blind spots of single statistics (worst-case detection 0.81 vs ≤ 0.10).
- Against the method it extends, LP-CPD is better on HASC and SKAB and makes a third of the false positives on HAR,
  and it is 12–25× faster per step than the authors' code.

**Weak or at risk**
- LP-CPD is not the clear accuracy winner: it ranks 1st (HAR), 2nd (HASC) and 3rd (SKAB), with no significant F1
  difference from the best baseline on any dataset. The paper's claim must be "calibrated and competitive", not
  "state of the art accuracy".
- TEP: reference-anchored monitors detect faults about three times faster at the same calibrated level.
- Offline KCP is more accurate everywhere (expected, but reviewers will note it).
- BOCPD uses a diagonal Gaussian model; no neural or foundation-model baseline.

**Novelty threats** (unchanged): simulated window maxima (Martin et al. 2026), conformal e-detectors
(Bhattacharyya and Ramdas 2026), the exact split-conformal hazard (Ramdas et al. 2026, App. A.4). The paper positions
against all three; the distinct elements are block maxima of overlapping-window statistics, the union of heterogeneous
channels, the robustness bounds, and the SWCPD diagnosis.

**Venue.** The draft is written to the NeurIPS 9-page format and its main text now fits in 9 pages. For ICML (8 pages,
two columns) it would need a further cut of about one page.
