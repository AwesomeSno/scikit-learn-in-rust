# BenchAtlas: results by case

[Protocol and limitations](iteration-replay.md) · [Counts](#counts-by-criterion) · [Joint wins](#changes-in-joint-wins) · [Timing conditions](#timing-conditions) · [Matched options](#speedups-with-matching-explicit-options)

Archived recordings: [v9](benchatlas-v9/screen.jsonl) · [Previous](parity-replay-previous.jsonl) · [Proposed](parity-replay-proposed.jsonl)

Each cell lists unmet requirements against scikit-learn. Quality uses the primary metric rounded to six decimals. Fit and prediction use elapsed time. Peak is sampled worker RSS. Each screen has one round; the three screens had different timing conditions.

## Requirements missed by case

| Case | v9 | Previous | Proposed |
|---|---|---|---|
| 01 cancer · LogisticRegression | all pass | all pass | all pass |
| 02 cancer · ExtraTreesClassifier (32 trees) | all pass | all pass | all pass |
| 03 cancer · HistGradientBoostingClassifier | all pass | all pass | all pass |
| 04 concrete · Ridge | all pass | all pass | all pass |
| 05 concrete · ExtraTreesRegressor (32 trees) | all pass | all pass | all pass |
| 06 concrete · HistGradientBoostingRegressor | all pass | all pass | prediction |
| 07 bike · Ridge | all pass | all pass | fit |
| 08 bike · Ridge calendar | fit, prediction | fit | fit, prediction |
| 09 bike · ExtraTreesRegressor (32 trees) | fit, prediction | fit, prediction | fit, prediction |
| 10 bike · HistGradientBoostingRegressor | all pass | fit | all pass |
| 11 housing · Ridge | all pass | fit | fit |
| 12 housing · ExtraTreesRegressor (32 trees) | quality, fit | quality | quality, fit |
| 13 housing · HistGradientBoostingRegressor | fit | all pass | all pass |
| 14 bank · LogisticRegression | quality | quality, fit, prediction | quality, fit, prediction |
| 15 bank · ExtraTreesClassifier (32 trees) | quality, fit | quality, prediction | quality |
| 16 bank · HistGradientBoostingClassifier | all pass | fit, prediction | all pass |
| 17 fraud · LogisticRegression | quality, fit, prediction, peak | quality, fit, prediction, peak | quality, fit, prediction, peak |
| 18 fraud · ExtraTreesClassifier (32 trees) | quality | quality | quality |
| 19 fraud · HistGradientBoostingClassifier | fit | fit | fit |
| 20 har · LogisticRegression | quality, fit, prediction | quality, fit, prediction | quality, prediction |
| 21 har · ExtraTreesClassifier (32 trees) | quality | quality, prediction | quality, fit, prediction |
| 22 har · HistGradientBoostingClassifier | fit | fit | fit |
| 23 cover · LogisticRegression | peak | fit, prediction, peak | peak |
| 24 fashion · RidgeClassifier | prediction | all pass | prediction |
| 25 news · MultinomialNB | prediction | prediction | prediction |
| 26 imdb · MultinomialNB | fit, peak | peak | peak |
| 27 movies · Ridge | fit, prediction | fit, prediction | fit |
| 28 adult · LogisticRegression | fit, prediction | fit, prediction | prediction, peak |
| 29 ames · Ridge | fit | all pass | fit |
| 30 ecg · ExtraTreesClassifier (32 trees) | quality | quality, prediction | quality |
| 31 energy · Ridge fold1 | all pass | all pass | all pass |
| 32 energy · Ridge fold2 | all pass | all pass | all pass |
| 33 energy · Ridge fold3 | all pass | all pass | prediction |
| 34 energy · Ridge fold4 | all pass | prediction | fit |
| 35 energy · Ridge fold5 | all pass | all pass | all pass |
| 36 thyroid · IsolationForest (64 trees) seed42 | quality | quality | quality |
| 37 thyroid · IsolationForest (64 trees) seed43 | quality | quality | quality |
| 38 thyroid · IsolationForest (64 trees) seed44 | all pass | all pass | all pass |
| 39 shuttle · IsolationForest (64 trees) seed42 | quality | quality | quality |
| 40 shuttle · IsolationForest (64 trees) seed43 | all pass | all pass | all pass |
| 41 shuttle · IsolationForest (64 trees) seed44 | all pass | all pass | all pass |
| 42 veterans · LogisticRegression fold1 | all pass | fit | fit |
| 43 veterans · LogisticRegression fold2 | all pass | fit | fit |
| 44 veterans · LogisticRegression fold3 | all pass | fit | fit |
| 45 veterans · LogisticRegression fold4 | all pass | fit | fit |
| 46 veterans · LogisticRegression fold5 | fit | all pass | fit |
| 47 electricity · GaussianNB raw | all pass | all pass | all pass |
| 48 electricity · GaussianNB history | all pass | all pass | all pass |
| 49 digits · KMeans seed42 | fit, prediction | fit, prediction | fit, prediction |
| 50 digits · KMeans seed43 | fit | fit, prediction | fit |
| 51 digits · KMeans seed44 | fit | fit, prediction | fit, prediction |
| 52 mnist · KMeans pixels | prediction | fit, prediction | prediction, peak |
| 53 mnist · KMeans PCA32 | fit, prediction | fit, prediction | fit, prediction |
| 54 cifar · RidgeClassifier | prediction | prediction | fit, prediction |
| 55 esc · RidgeClassifier fold1 | all pass | all pass | prediction |
| 56 esc · RidgeClassifier fold2 | all pass | all pass | fit |
| 57 esc · RidgeClassifier fold3 | all pass | all pass | all pass |
| 58 esc · RidgeClassifier fold4 | all pass | fit | prediction |
| 59 esc · RidgeClassifier fold5 | all pass | all pass | all pass |
| 60 mol · ExtraTreesClassifier (32 trees) | all pass | all pass | all pass |
| 61 arxiv · RidgeClassifier | prediction | all pass | all pass |
| 62 beir · TfidfTransformer | fit | all pass | fit, prediction |
| 63 credit · LogisticRegression | quality, fit, prediction, peak | quality, fit, prediction | quality, fit, prediction |
| 64 ieee · LogisticRegression | quality, fit, prediction, peak | quality, fit, prediction, peak | quality, fit, prediction, peak |
| 65 porto · LogisticRegression | fit, prediction, peak | fit, prediction, peak | fit, prediction, peak |
| 66 santander · LogisticRegression | fit, prediction, peak | fit, prediction, peak | fit, prediction, peak |
| 67 olist · LogisticRegression | fit | fit, prediction | fit, prediction |
| 68 rossmann · Ridge | prediction | prediction | prediction |
| 69 amazon · Ridge | all pass | all pass | all pass |
| 70 m5 · Ridge | prediction | fit | all pass |
| 71 taxi · Ridge | prediction | prediction | prediction |

All four passed in every screen: 17

Same single unmet requirement in every screen: 9

## Counts by criterion

| vs scikit-learn | v9 | Previous | Proposed | In all |
|---|---:|---:|---:|---:|
| Quality at least as high | 58 | 58 | 58 | 58 |
| Faster fit | 47 | 42 | 41 | 30 |
| Faster prediction | 51 | 45 | 45 | 36 |
| Lower peak | 64 | 65 | 63 | 62 |
| All four | 31 | 28 | 22 | 17 |
| All four and lower CPU in both phases | 29 | 23 | 18 | 15 |
| Also retain unrounded quality | 24 | 19 | 15 | 12 |
| fit: lower CPU | 45 | 50 | 51 | 41 |
| fit: slower on both clocks | 24 | 17 | 15 | 11 |
| fit: quality and ≥10× on both clocks | 7 | 10 | 9 | 5 |
| fit: quality and ≥100× on both clocks | 1 | 1 | 1 | 1 |
| predict: lower CPU | 50 | 52 | 53 | 48 |
| predict: slower on both clocks | 19 | 14 | 14 | 11 |
| predict: quality and ≥10× on both clocks | 3 | 7 | 8 | 2 |
| predict: quality and ≥100× on both clocks | 0 | 0 | 0 | 0 |
| Higher worker peak | 7 | 6 | 8 | 6 |
| Higher fit increase | 45 | 48 | 43 | 38 |
| Higher query increase | 66 | 64 | 58 | 56 |
| Projected: quality and faster fit + 1 × prediction on both clocks | 39 | 30 | 31 | 25 |
| Projected: quality and ≥10× for fit + 1 × prediction on both clocks | 4 | 8 | 7 | 3 |
| Projected: quality and ≥100× for fit + 1 × prediction on both clocks | 1 | 1 | 1 | 1 |
| Projected: quality and faster fit + 10 × prediction on both clocks | 40 | 31 | 31 | 23 |
| Projected: quality and ≥10× for fit + 10 × prediction on both clocks | 2 | 7 | 8 | 2 |
| Projected: quality and ≥100× for fit + 10 × prediction on both clocks | 1 | 1 | 1 | 1 |
| Projected: quality and faster fit + 100 × prediction on both clocks | 39 | 35 | 33 | 25 |
| Projected: quality and ≥10× for fit + 100 × prediction on both clocks | 2 | 5 | 6 | 2 |
| Projected: quality and ≥100× for fit + 100 × prediction on both clocks | 0 | 0 | 0 | 0 |

The first five rows and worker peak cover 71 cases. The others cover 69 batch cases. The last column counts the same cases across all three screens. Projections use one fit.

Joint wins that also retained unrounded quality and used less CPU in both phases in every screen (case numbers): 01, 02, 03, 05, 31, 38, 40, 41, 57, 59, 60, 69

## Primary score sensitivity

Rust better / tied / worse than scikit-learn. The six-decimal comparison determines joint wins.

| Screen | Six decimals | Eight decimals | Unrounded |
|---|---:|---:|---:|
| v9 | 14 / 44 / 13 | 15 / 42 / 14 | 21 / 29 / 21 |
| Previous | 14 / 44 / 13 | 15 / 42 / 14 | 21 / 29 / 21 |
| Proposed | 14 / 44 / 13 | 15 / 42 / 14 | 21 / 29 / 21 |

## Persistent quality gaps

Cases below scikit-learn at six decimals in every screen. Shortfalls use the unrounded scores in each metric's own units. Identical Rust scores appear once; otherwise values follow screen order: v9 / Previous / Proposed.

| Case | Metric | scikit-learn | Rust | Shortfall |
|---|---|---:|---:|---:|
| 12 housing · ExtraTreesRegressor (32 trees) | RMSE ↓ | 55111.230519269 | 56490.403819029 | 1379.17 |
| 14 bank · LogisticRegression | AP ↑ | 0.410913825 | 0.410905713 | 8.11283e-06 |
| 15 bank · ExtraTreesClassifier (32 trees) | AP ↑ | 0.429021968 | 0.428640126 | 0.000381841 |
| 17 fraud · LogisticRegression | AP ↑ | 0.740411884 | 0.737544242 | 0.00286764 |
| 18 fraud · ExtraTreesClassifier (32 trees) | AP ↑ | 0.795104864 | 0.785130831 | 0.00997403 |
| 20 har · LogisticRegression | Macro F1 ↑ | 0.954675104 | 0.954473105 | 0.000202 |
| 21 har · ExtraTreesClassifier (32 trees) | Macro F1 ↑ | 0.929380487 | 0.926774123 | 0.00260636 |
| 30 ecg · ExtraTreesClassifier (32 trees) | Macro F1 ↑ | 0.558710195 | 0.541780586 | 0.0169296 |
| 36 thyroid · IsolationForest (64 trees) seed42 | AP ↑ | 0.331932268 | 0.285304452 | 0.0466278 |
| 37 thyroid · IsolationForest (64 trees) seed43 | AP ↑ | 0.350106440 | 0.307203592 | 0.0429028 |
| 39 shuttle · IsolationForest (64 trees) seed42 | AP ↑ | 0.984914910 | 0.977412590 | 0.00750232 |
| 63 credit · LogisticRegression | ROC AUC ↑ | 0.737893433 | 0.737887242 | 6.19142e-06 |
| 64 ieee · LogisticRegression | ROC AUC ↑ | 0.770620023 | 0.768766741 | 0.00185328 |

## Timing conditions

Fixed set of scikit-learn fits that used at least 50 ms of CPU in v9.

| Screen | Fits | Elapsed / CPU, median [range] | Above 2 |
|---|---:|---:|---:|
| v9 | 23 | 1.014259 [1.004766, 1.117082] | 0 |
| Previous | 23 | 2.753907 [1.325030, 7.114407] | 17 |
| Proposed | 23 | 2.628552 [1.204807, 5.865021] | 14 |

## Coverage by dataset

Of 36 datasets, how many passed on **at least one / every** recorded case? The last column requires the same case to pass in every screen before grouping. Joint means all four criteria on one case. A dataset can include several estimators, seeds, representations or folds.

| Criterion | v9 | Previous | Proposed | In all |
|---|---:|---:|---:|---:|
| quality | 33 / 27 | 33 / 27 | 33 / 27 | 33 / 27 |
| fit | 25 / 18 | 25 / 18 | 25 / 17 | 16 / 13 |
| prediction | 22 / 18 | 20 / 16 | 23 / 15 | 16 / 10 |
| peak | 30 / 29 | 31 / 30 | 30 / 28 | 29 / 27 |
| joint | 13 / 7 | 16 / 9 | 14 / 6 | 9 / 4 |

## Persistent gaps by estimator

Counts of cases with lower primary quality, slower on both clocks, or using more memory than scikit-learn in every screen. Phase increases use each phase's own starting RSS. Each GaussianNB stream shares one CPU interval and one RSS measurement across updates and predictions.

| Estimator | Cases | Quality | Slower fit / prediction | Higher peak | Higher fit / query increase |
|---|---:|---:|---:|---:|---:|
| ExtraTreesClassifier | 6 | 4 | 0 / 0 | 0 | 4 / 3 |
| ExtraTreesRegressor | 3 | 1 | 1 / 0 | 0 | 0 / 3 |
| GaussianNB | 2 | 0 | — | 0 | — |
| HistGradientBoostingClassifier | 4 | 0 | 2 / 0 | 0 | 1 / 4 |
| HistGradientBoostingRegressor | 3 | 0 | 0 / 0 | 0 | 2 / 3 |
| IsolationForest | 6 | 3 | 0 / 0 | 0 | 0 / 4 |
| KMeans | 5 | 0 | 3 / 2 | 0 | 2 / 4 |
| LogisticRegression | 16 | 5 | 3 / 5 | 5 | 14 / 15 |
| MultinomialNB | 2 | 0 | 0 / 1 | 1 | 2 / 1 |
| Ridge | 15 | 0 | 2 / 2 | 0 | 12 / 13 |
| RidgeClassifier | 8 | 0 | 0 / 1 | 0 | 0 / 5 |
| TfidfTransformer | 1 | 0 | 0 / 0 | 0 | 1 / 1 |

## Changes in joint wins

| Comparison | Retained | Gained (case numbers) | Lost (case numbers) |
|---|---:|---|---|
| v9 → Previous | 22 | 13, 24, 29, 46, 61, 62 | 10, 11, 16, 34, 42, 43, 44, 45, 58 |
| v9 → Proposed | 19 | 13, 61, 70 | 06, 07, 11, 33, 34, 42, 43, 44, 45, 55, 56, 58 |
| Previous → Proposed | 19 | 10, 16, 70 | 06, 07, 24, 29, 33, 46, 55, 56, 62 |

## Repeating the unchanged Rust control

Both replays used the same control build and scikit-learn version. Counts compare those two engines only. Each row covers 71 cases.

| Criterion | Passed both | First only | Second only | Neither |
|---|---:|---:|---:|---:|
| quality | 58 | 0 | 0 | 13 |
| fit | 36 | 4 | 7 | 24 |
| prediction | 41 | 5 | 7 | 18 |
| peak | 64 | 1 | 0 | 6 |
| joint | 23 | 3 | 3 | 42 |

## Electricity streams

Rust / scikit-learn, median milliseconds. CPU covers the entire replay. Elapsed totals cover only the initial fit, subsequent updates and predictions. These two cases are excluded from the batch speedup counts.

| Screen | Features | Accuracy | Replay CPU | Update elapsed | Prediction elapsed | Worker peak MiB |
|---|---|---:|---:|---:|---:|---:|
| v9 | raw | 0.724883 / 0.724883 | 322.79 / 8428.69 | 252.01 / 5903.49 | 60.66 / 2573.41 | 66.62 / 111.38 |
| v9 | history | 0.899102 / 0.899102 | 315.29 / 10539.69 | 250.23 / 7451.35 | 57.20 / 3245.07 | 65.19 / 108.55 |
| Previous | raw | 0.724883 / 0.724883 | 617.98 / 18245.81 | 1111.90 / 20463.10 | 237.97 / 8657.07 | 66.55 / 111.81 |
| Previous | history | 0.899102 / 0.899102 | 637.72 / 16706.35 | 1037.84 / 13652.06 | 181.55 / 6007.71 | 64.70 / 109.41 |
| Proposed | raw | 0.724883 / 0.724883 | 688.23 / 23925.28 | 1851.25 / 42509.16 | 449.46 / 19668.48 | 66.39 / 111.66 |
| Proposed | history | 0.899102 / 0.899102 | 731.48 / 33794.95 | 2546.37 / 185529.56 | 476.66 / 81132.46 | 65.16 / 96.14 |

## Speedups with matching explicit options

Restrict the batch cases to the 67 with the same recorded options for both engines. This excludes the high-precision Rossmann and Taxi fits and their predictions. Internal algorithms and library defaults can still differ. Entries count cases that reached the threshold on both clocks with **six-decimal / unrounded** quality retained.

| Phase | Factor | v9 | Previous | Proposed | In all |
|---|---:|---:|---:|---:|---:|
| fit | 10× | 5 / 3 | 8 / 5 | 7 / 6 | 3 / 3 |
| fit | 100× | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| predict | 10× | 3 / 3 | 7 / 7 | 8 / 5 | 2 / 2 |
| predict | 100× | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |

## Cases reaching 10× in every screen

Scikit-learn / Rust, CPU and elapsed ratios. Selection uses both clocks and six-decimal primary quality. The last column checks whether quality also held before rounding in every screen. Fit + N uses projected full batches. Rossmann and Taxi use high-precision scikit-learn solvers.

| Phase | Case | v9 | Previous | Proposed | Unrounded quality held |
|---|---|---:|---:|---:|---|
| fit | 38 thyroid · IsolationForest (64 trees) seed44 | 37.55 / 38.54 | 53.13 / 110.05 | 50.58 / 31.40 | Yes |
| fit | 40 shuttle · IsolationForest (64 trees) seed43 | 43.79 / 44.41 | 43.39 / 85.62 | 59.30 / 140.26 | Yes |
| fit | 41 shuttle · IsolationForest (64 trees) seed44 | 42.03 / 43.38 | 46.65 / 34.18 | 55.10 / 92.23 | Yes |
| fit | 68 rossmann · Ridge | 18.34 / 18.29 | 15.18 / 14.10 | 15.39 / 16.66 | No |
| fit | 71 taxi · Ridge | 905.03 / 910.35 | 820.91 / 1024.99 | 742.56 / 453.45 | Yes |
| predict | 02 cancer · ExtraTreesClassifier (32 trees) | 10.16 / 10.17 | 19.04 / 22.16 | 18.54 / 29.41 | Yes |
| predict | 31 energy · Ridge fold1 | 11.15 / 13.41 | 11.57 / 21.95 | 10.82 / 11.23 | Yes |
| fit + 1 | 38 thyroid · IsolationForest (64 trees) seed44 | 21.44 / 21.97 | 27.00 / 62.52 | 27.26 / 17.25 | Yes |
| fit + 1 | 68 rossmann · Ridge | 18.04 / 18.00 | 14.98 / 14.00 | 15.18 / 16.40 | No |
| fit + 1 | 71 taxi · Ridge | 763.06 / 767.86 | 677.58 / 746.78 | 614.60 / 355.51 | Yes |
| fit + 10 | 68 rossmann · Ridge | 15.72 / 15.71 | 13.39 / 13.12 | 13.56 / 14.43 | No |
| fit + 10 | 71 taxi · Ridge | 316.52 / 318.92 | 263.64 / 216.97 | 241.08 / 120.83 | Yes |
| fit + 100 | 31 energy · Ridge fold1 | 10.87 / 13.07 | 11.38 / 20.50 | 10.98 / 12.15 | Yes |
| fit + 100 | 71 taxi · Ridge | 46.47 / 46.85 | 37.36 / 26.89 | 34.36 / 16.01 | Yes |

## Persistently slower phases

Excess elapsed / CPU milliseconds over scikit-learn on both clocks in every screen. Sorted by the final screen's CPU difference within each phase.

| Phase | Case | v9 | Previous | Proposed |
|---|---|---:|---:|---:|
| fit | 22 har · HistGradientBoostingClassifier | 904.69 / 899.042 | 1285.39 / 1773.38 | 5533.64 / 1603.2 |
| fit | 19 fraud · HistGradientBoostingClassifier | 476.718 / 472.77 | 13127.1 / 1532.59 | 1245.22 / 704.586 |
| fit | 64 ieee · LogisticRegression | 1160.57 / 483.476 | 6451.22 / 582.366 | 1640.98 / 468.066 |
| fit | 27 movies · Ridge | 78.8789 / 77.605 | 518.245 / 108.286 | 516.04 / 119.576 |
| fit | 65 porto · LogisticRegression | 86.2582 / 83.1095 | 2917.56 / 171.895 | 283.189 / 73.9145 |
| fit | 66 santander · LogisticRegression | 55.4667 / 56.0845 | 824.35 / 84.9595 | 76.2608 / 59.252 |
| fit | 53 mnist · KMeans PCA32 | 38.6417 / 38.848 | 656.231 / 36.7565 | 310.971 / 49.1595 |
| fit | 09 bike · ExtraTreesRegressor (32 trees) | 677.547 / 118.72 | 337.316 / 76.4735 | 103.446 / 31.6265 |
| fit | 51 digits · KMeans seed44 | 1.25694 / 1.4685 | 247.45 / 2.006 | 266.707 / 2.382 |
| fit | 50 digits · KMeans seed43 | 1.06133 / 1.1615 | 31.373 / 0.48 | 263.358 / 1.795 |
| fit | 08 bike · Ridge calendar | 2.9115 / 2.9 | 31.1445 / 7.4875 | 1.50458 / 1.1635 |
| predict | 71 taxi · Ridge | 3.42969 / 3.4245 | 31.9132 / 5.8035 | 63.3223 / 6.1895 |
| predict | 66 santander · LogisticRegression | 1.15829 / 1.3065 | 127.841 / 5.3045 | 40.7107 / 4.2845 |
| predict | 52 mnist · KMeans pixels | 8.48346 / 8.441 | 7.78431 / 3.624 | 30.0219 / 4.1005 |
| predict | 64 ieee · LogisticRegression | 20.7252 / 1.0615 | 15.5686 / 1.572 | 55.8158 / 1.5935 |
| predict | 65 porto · LogisticRegression | 0.623666 / 0.872 | 40.7125 / 2.211 | 26.092 / 1.516 |
| predict | 20 har · LogisticRegression | 0.702416 / 0.703 | 70.5055 / 0.782 | 32.094 / 0.8515 |
| predict | 68 rossmann · Ridge | 0.528207 / 0.5195 | 0.4805 / 0.298 | 0.230688 / 0.374 |
| predict | 63 credit · LogisticRegression | 0.969666 / 0.299 | 2.86004 / 0.4425 | 22.2226 / 0.273 |
| predict | 54 cifar · RidgeClassifier | 0.240375 / 0.205 | 0.300041 / 0.3525 | 4.80483 / 0.259 |
| predict | 53 mnist · KMeans PCA32 | 0.157792 / 0.1775 | 4.57785 / 0.0155 | 8.26554 / 0.1945 |
| predict | 25 news · MultinomialNB | 2.11898 / 2.043 | 67.3701 / 4.5405 | 0.948 / 0.1105 |

## Persistent memory gaps

Cases with higher sampled worker peak RSS in every screen. Values are Rust minus scikit-learn in MiB: **worker peak / fit increase / prediction increase**. Each phase has its own starting RSS. Positive differences mean Rust used more.

| Case | v9 | Previous | Proposed |
|---|---:|---:|---:|
| 17 fraud · LogisticRegression | +2.36 / +48.91 / +4.20 | +2.72 / +51.30 / +4.23 | +0.70 / +47.42 / +4.19 |
| 23 cover · LogisticRegression | +91.19 / +150.42 / -2.23 | +127.95 / +126.91 / -0.88 | +130.36 / -20.56 / -50.77 |
| 26 imdb · MultinomialNB | +7.28 / +52.75 / -0.45 | +28.69 / +20.48 / +7.17 | +7.84 / +51.50 / -4.31 |
| 64 ieee · LogisticRegression | +77.67 / +131.53 / +2.56 | +67.97 / +253.11 / +33.28 | +70.45 / +129.81 / +2.22 |
| 65 porto · LogisticRegression | +158.75 / +212.06 / +3.83 | +169.58 / +328.59 / +53.00 | +182.41 / +49.30 / +2.58 |
| 66 santander · LogisticRegression | +187.94 / +242.38 / +4.62 | +186.78 / +281.36 / +5.22 | +187.56 / +241.81 / +4.31 |

Number of batch cases with a lower worker peak and a larger increase in the named phase in every screen:

- fit: 31
- predict: 50
