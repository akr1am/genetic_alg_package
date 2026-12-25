# Experimental Results Summary

Generated automatically by `experiments/run_experiments.py` (15 seeds per configuration).

# Part V — 8-Factor Experimental Study (Rosenbrock 2D)

Baseline setup: `dim=2`, bounds `[-5, 5]`, `pop_size=40`, `generations=50`, `Pc=0.85`, `Pm=0.10`, `Tournament(3)`, `SBX(15)`, `Gaussian(0.05)`, `Elitist(0.05)`, `15` independent seeds.

## Factor 1: Population Size

| Configuration | Runs | Best      | Mean ± Std    | Median | Gens (Mean ± Std) | Time s (Mean ± Std) |
| ------------- | ---- | --------- | ------------- | ------ | ----------------- | ------------------- |
| Pop 20        | 15   | 0.04476   | 1.521 ± 2.65  | 0.5781 | 50.0 ± 0.0        | 0.399 ± 0.044       |
| Pop 40        | 15   | 0.001166  | 0.311 ± 0.258 | 0.2189 | 50.0 ± 0.0        | 0.747 ± 0.036       |
| Pop 80        | 15   | 3.664e-06 | 0.1383 ± 0.23 | 0.0259 | 50.0 ± 0.0        | 1.381 ± 0.075       |

Wilcoxon signed-rank tests (paired across seeds, alpha = 0.05):
- **Pop 80 vs Pop 20**: statistic = 8, p = 0.001526 (significant)

## Factor 2: Crossover Probability (Pc)

| Configuration | Runs | Best      | Mean ± Std     | Median | Gens (Mean ± Std) | Time s (Mean ± Std) |
| ------------- | ---- | --------- | -------------- | ------ | ----------------- | ------------------- |
| Pc = 0.60     | 15   | 0.0005012 | 0.3695 ± 0.394 | 0.2082 | 50.0 ± 0.0        | 0.620 ± 0.029       |
| Pc = 0.85     | 15   | 0.001166  | 0.311 ± 0.258  | 0.2189 | 50.0 ± 0.0        | 0.634 ± 0.018       |
| Pc = 0.95     | 15   | 0.001986  | 0.3427 ± 0.362 | 0.2259 | 50.0 ± 0.0        | 0.653 ± 0.042       |

## Factor 3: Mutation Probability (Pm)

| Configuration | Runs | Best      | Mean ± Std     | Median  | Gens (Mean ± Std) | Time s (Mean ± Std) |
| ------------- | ---- | --------- | -------------- | ------- | ----------------- | ------------------- |
| Pm = 0.01     | 15   | 0.0008877 | 0.4618 ± 0.363 | 0.424   | 50.0 ± 0.0        | 0.635 ± 0.018       |
| Pm = 0.10     | 15   | 0.001166  | 0.311 ± 0.258  | 0.2189  | 50.0 ± 0.0        | 0.633 ± 0.015       |
| Pm = 0.30     | 15   | 5.183e-06 | 0.0386 ± 0.059 | 0.01086 | 50.0 ± 0.0        | 0.633 ± 0.013       |

## Factor 4: Selection Strategy

| Configuration | Runs | Best      | Mean ± Std      | Median   | Gens (Mean ± Std) | Time s (Mean ± Std) |
| ------------- | ---- | --------- | --------------- | -------- | ----------------- | ------------------- |
| Roulette      | 15   | 1.617e-06 | 0.09189 ± 0.163 | 0.009824 | 50.0 ± 0.0        | 0.575 ± 0.041       |
| SUS           | 15   | 4.652e-06 | 0.1315 ± 0.158  | 0.09568  | 50.0 ± 0.0        | 0.558 ± 0.007       |
| Rank          | 15   | 0.0005135 | 0.2856 ± 0.249  | 0.196    | 50.0 ± 0.0        | 0.561 ± 0.008       |
| Tournament(3) | 15   | 0.001166  | 0.311 ± 0.258   | 0.2189   | 50.0 ± 0.0        | 0.636 ± 0.013       |

Wilcoxon signed-rank tests (paired across seeds, alpha = 0.05):
- **Tournament(3) vs Roulette**: statistic = 0, p = 6.104e-05 (significant)

## Factor 5: Crossover Operator (Real-Valued)

| Configuration | Runs | Best      | Mean ± Std      | Median  | Gens (Mean ± Std) | Time s (Mean ± Std) |
| ------------- | ---- | --------- | --------------- | ------- | ----------------- | ------------------- |
| SBX           | 15   | 0.001166  | 0.311 ± 0.258   | 0.2189  | 50.0 ± 0.0        | 0.637 ± 0.015       |
| BLX-alpha     | 15   | 3.601e-10 | 0.08437 ± 0.118 | 0.01864 | 50.0 ± 0.0        | 0.620 ± 0.010       |
| Arithmetic    | 15   | 5.841e-07 | 0.1453 ± 0.202  | 0.06047 | 50.0 ± 0.0        | 0.595 ± 0.004       |

Wilcoxon signed-rank tests (paired across seeds, alpha = 0.05):
- **SBX vs Arithmetic**: statistic = 30, p = 0.0946 (not significant)

## Factor 6: Replacement Strategy

| Configuration  | Runs | Best     | Mean ± Std     | Median | Gens (Mean ± Std) | Time s (Mean ± Std) |
| -------------- | ---- | -------- | -------------- | ------ | ----------------- | ------------------- |
| Generational   | 15   | 0.002434 | 0.4263 ± 0.376 | 0.4351 | 50.0 ± 0.0        | 0.628 ± 0.010       |
| Elitist(0.05)  | 15   | 0.001166 | 0.311 ± 0.258  | 0.2189 | 50.0 ± 0.0        | 0.630 ± 0.015       |
| SteadyState(2) | 15   | 0.002604 | 0.8719 ± 1.12  | 0.618  | 50.0 ± 0.0        | 0.137 ± 0.001       |

Wilcoxon signed-rank tests (paired across seeds, alpha = 0.05):
- **Elitist(0.05) vs Generational**: statistic = 34, p = 0.1514 (not significant)

## Factor 7: Elitism Rate

| Configuration | Runs | Best      | Mean ± Std     | Median | Gens (Mean ± Std) | Time s (Mean ± Std) |
| ------------- | ---- | --------- | -------------- | ------ | ----------------- | ------------------- |
| E = 0.00      | 15   | 0.001021  | 0.4092 ± 0.388 | 0.3625 | 50.0 ± 0.0        | 0.634 ± 0.010       |
| E = 0.02      | 15   | 0.0008968 | 0.4124 ± 0.391 | 0.4272 | 50.0 ± 0.0        | 0.627 ± 0.007       |
| E = 0.05      | 15   | 0.001166  | 0.311 ± 0.258  | 0.2189 | 50.0 ± 0.0        | 0.631 ± 0.014       |
| E = 0.15      | 15   | 1.945e-06 | 0.3453 ± 0.362 | 0.1664 | 50.0 ± 0.0        | 0.629 ± 0.007       |

## Factor 8: 5 GA Variants (Rosenbrock 2D)

| Configuration   | Runs | Best      | Mean ± Std     | Median  | Gens (Mean ± Std) | Time s (Mean ± Std) |
| --------------- | ---- | --------- | -------------- | ------- | ----------------- | ------------------- |
| Simple GA       | 15   | 0.002434  | 0.4263 ± 0.376 | 0.4351  | 50.0 ± 0.0        | 0.630 ± 0.011       |
| Elitist GA      | 15   | 0.001166  | 0.311 ± 0.258  | 0.2189  | 50.0 ± 0.0        | 0.642 ± 0.032       |
| Steady-State GA | 15   | 0.002604  | 0.8719 ± 1.12  | 0.618   | 50.0 ± 0.0        | 0.144 ± 0.009       |
| Adaptive GA     | 15   | 0.0002422 | 0.2418 ± 0.361 | 0.1287  | 50.0 ± 0.0        | 0.639 ± 0.018       |
| Memetic GA      | 15   | 1.523e-06 | 0.1379 ± 0.28  | 0.01026 | 50.0 ± 0.0        | 0.817 ± 0.052       |

Wilcoxon signed-rank tests (paired across seeds, alpha = 0.05):
- **Elitist GA vs Simple GA**: statistic = 34, p = 0.1514 (not significant)
- **Memetic GA vs Elitist GA**: statistic = 18, p = 0.01508 (significant)
- **Adaptive GA vs Elitist GA**: statistic = 41, p = 0.3028 (not significant)

### Comparison vs Classical Numerical Solver (`scipy.optimize.minimize`, BFGS)
- **BFGS**: f(x) = `2.0243e-11` at `[0.999996, 0.999991]`
- **Best Memetic GA**: f(x) = `1.5227e-06` at `[1.001233, 1.002462]`

# Deliverable D3 — Application C2: Hyperparameter Optimization

Dataset: `sklearn.datasets.load_breast_cancer` (569 samples, 30 features, binary). Model: `DecisionTreeClassifier`. Evaluation: strict 80/20 stratified train/test holdout + 5-fold stratified CV on training set only. `15` independent seeds.

### Default Baseline `DecisionTreeClassifier`
- 5-fold CV accuracy (train split): **0.9165** (error = `0.0835`)
- Held-out test accuracy: **0.9123**

## C2: Crossover Operator Comparison (IntegerChromosome)

| Configuration | Runs | Best    | Mean ± Std        | Median  | Gens (Mean ± Std) | Time s (Mean ± Std) |
| ------------- | ---- | ------- | ----------------- | ------- | ----------------- | ------------------- |
| One-Point     | 15   | 0.05055 | 0.05685 ± 0.00298 | 0.05714 | 10.0 ± 0.0        | 3.993 ± 0.558       |
| Two-Point     | 15   | 0.05055 | 0.05773 ± 0.00394 | 0.05934 | 10.0 ± 0.0        | 3.005 ± 0.669       |
| Uniform       | 15   | 0.05275 | 0.05875 ± 0.00337 | 0.05934 | 10.0 ± 0.0        | 2.588 ± 0.623       |

Wilcoxon signed-rank tests (paired across seeds, alpha = 0.05):
- **Uniform vs One-Point**: statistic = 18, p = 0.1637 (not significant)

## C2: 5 GA Variants (Hyperparameter Optimization)

| Configuration   | Runs | Best    | Mean ± Std        | Median  | Gens (Mean ± Std) | Time s (Mean ± Std) |
| --------------- | ---- | ------- | ----------------- | ------- | ----------------- | ------------------- |
| Simple GA       | 15   | 0.05495 | 0.05993 ± 0.00316 | 0.05934 | 10.0 ± 0.0        | 2.499 ± 0.639       |
| Elitist GA      | 15   | 0.05275 | 0.05875 ± 0.00337 | 0.05934 | 10.0 ± 0.0        | 0.040 ± 0.002       |
| Steady-State GA | 15   | 0.05495 | 0.06125 ± 0.0037  | 0.06154 | 10.0 ± 0.0        | 0.570 ± 0.143       |
| Adaptive GA     | 15   | 0.05055 | 0.05788 ± 0.00368 | 0.05934 | 10.0 ± 0.0        | 1.635 ± 0.864       |
| Memetic GA      | 15   | 0.05275 | 0.05729 ± 0.00316 | 0.05714 | 10.0 ± 0.0        | 2.055 ± 0.448       |

Wilcoxon signed-rank tests (paired across seeds, alpha = 0.05):
- **Elitist GA vs Simple GA**: statistic = 12.5, p = 0.2274 (not significant)
- **Adaptive GA vs Elitist GA**: statistic = 9.5, p = 0.2258 (not significant)
- **Memetic GA vs Elitist GA**: statistic = 0, p = 0.02314 (significant)

### C2 Held-Out Test Accuracy (Never Seen During Evolution)

| Variant | Mean CV Acc | Best CV Acc | Mean Test Acc | Best Run Test Acc | Best Hyperparameters |
| ------- | ----------- | ----------- | ------------- | ----------------- | -------------------- |
| Simple GA | 0.9401 | 0.9451 | 0.9269 | 0.9474 | `{'max_depth': 16, 'min_samples_split': 8, 'min_samples_leaf': 1, 'criterion': 'gini', 'max_features': 'log2'}` |
| Elitist GA | 0.9412 | 0.9473 | 0.9175 | 0.9474 | `{'max_depth': 18, 'min_samples_split': 5, 'min_samples_leaf': 1, 'criterion': 'gini', 'max_features': 'log2'}` |
| Steady-State GA | 0.9388 | 0.9451 | 0.9175 | 0.9211 | `{'max_depth': 7, 'min_samples_split': 11, 'min_samples_leaf': 3, 'criterion': 'gini', 'max_features': 'log2'}` |
| Adaptive GA | 0.9421 | 0.9495 | 0.9222 | 0.9474 | `{'max_depth': 5, 'min_samples_split': 5, 'min_samples_leaf': 1, 'criterion': 'gini', 'max_features': 'log2'}` |
| Memetic GA | 0.9427 | 0.9473 | 0.9187 | 0.9474 | `{'max_depth': 18, 'min_samples_split': 5, 'min_samples_leaf': 1, 'criterion': 'gini', 'max_features': 'log2'}` |
