# Deliverables D3 & D4 — Scientific Application (C2) & Experimental Report

> All numerical results below were produced by running `python experiments/run_experiments.py` (15 independent random seeds per configuration). Raw CSV tables live in `results/` and 300 DPI PNG plots live in `figures/`.

---

## Deliverable D3 — Primary Application: Hyperparameter Optimization (Application C2)

### 1. Problem Formulation
We optimize the hyperparameters of a scikit-learn `DecisionTreeClassifier` on the **Breast Cancer Wisconsin Diagnostic** dataset (`sklearn.datasets.load_breast_cancer`: 569 samples, 30 numerical features, binary classification).

To **prevent data leakage** strictly as required by the project specification:
1. The dataset is split once with stratification into **80% training (`455` samples)** and **20% held-out test (`114` samples)** (`random_state=42`).
2. The held-out test set is **never accessed** during evolution.
3. Each chromosome's fitness is its mean **5-fold stratified cross-validation classification error** computed strictly on the training set:

$$J(X) = 1 - \frac{1}{5}\sum_{k=1}^{5} \text{Accuracy}_k(X)$$

The GA **minimizes** $J(X)$ (equivalently maximizing 5-fold CV accuracy). A fixed `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` ensures every chromosome is evaluated on the exact same folds, and fitness values are cached by `chromosome.genes.tobytes()` to avoid redundant model fits.

### 2. Chromosome Design (`IntegerChromosome`, length 5)

| Gene | Hyperparameter | Bounds | Decoding |
| --- | --- | --- | --- |
| `gene[0]` | `max_depth` | `[1, 20]` | Integer depth directly |
| `gene[1]` | `min_samples_split` | `[2, 20]` | Integer minimum split size directly |
| `gene[2]` | `min_samples_leaf` | `[1, 15]` | Integer minimum leaf size directly |
| `gene[3]` | `criterion` | `[0, 2]` | `0="gini"`, `1="entropy"`, `2="log_loss"` |
| `gene[4]` | `max_features` | `[0, 2]` | `0=None`, `1="sqrt"`, `2="log2"` |

Because every hyperparameter is discrete (integer counts or finite categorical choices), `IntegerChromosome` provides an exact, valid representation without rounding or continuous-to-discrete drift.

### 3. Operator Justification
- **Selection:** `TournamentSelection(tournament_size=3)` gives stable selection pressure without fitness-scaling sensitivity (important when CV errors sit in a narrow band around `0.05–0.09`).
- **Crossover:** `OnePointCrossover`, `TwoPointCrossover`, and `UniformCrossover` all preserve integer validity and gene bounds. `UniformCrossover` avoids positional bias between independent hyperparameters (e.g., combining `max_depth` from parent 1 with `max_features` from parent 2).
- **Mutation:** `RandomResettingMutation` resamples individual genes uniformly within their own `[lower[i], upper[i]]` bounds, preserving validity by construction.
- **Local Search (Variant 5 — Memetic GA):** `IntegerHillClimbingLocalSearch(max_steps=6)` tests single-gene `±1` steps on the current best individual, fine-tuning discrete values like `max_depth` or `min_samples_split` within bounds.

### 4. Baseline vs. GA-Tuned Results

Default `DecisionTreeClassifier(random_state=42)` baseline:
- **5-fold CV accuracy (train split):** `0.9165` (error = `0.0835`)
- **Held-out test accuracy:** `0.9123`

| Variant | Mean CV Acc | Best CV Acc | Mean Test Acc | Best Run Test Acc | Best Hyperparameters |
| --- | --- | --- | --- | --- | --- |
| Simple GA | 0.9401 | 0.9451 | 0.9269 | 0.9474 | `{'max_depth': 16, 'min_samples_split': 8, 'min_samples_leaf': 1, 'criterion': 'gini', 'max_features': 'log2'}` |
| Elitist GA | 0.9412 | 0.9473 | 0.9175 | 0.9474 | `{'max_depth': 18, 'min_samples_split': 5, 'min_samples_leaf': 1, 'criterion': 'gini', 'max_features': 'log2'}` |
| Steady-State GA | 0.9388 | 0.9451 | 0.9175 | 0.9211 | `{'max_depth': 7, 'min_samples_split': 11, 'min_samples_leaf': 3, 'criterion': 'gini', 'max_features': 'log2'}` |
| Adaptive GA | 0.9421 | 0.9495 | 0.9222 | 0.9474 | `{'max_depth': 5, 'min_samples_split': 5, 'min_samples_leaf': 1, 'criterion': 'gini', 'max_features': 'log2'}` |
| Memetic GA | 0.9427 | 0.9473 | 0.9187 | 0.9474 | `{'max_depth': 18, 'min_samples_split': 5, 'min_samples_leaf': 1, 'criterion': 'gini', 'max_features': 'log2'}` |

**Key findings:**
- Every GA variant outperformed the default baseline on **both** mean 5-fold CV accuracy (`0.9165 → 0.9388–0.9427`, **+2.2 to +2.6 percentage points**) and mean held-out test accuracy (`0.9123 → 0.9175–0.9269`), with best individual runs reaching **`0.9495` CV** and **`0.9474` test**.
- Notice every variant consistently discovered `criterion='gini'` and `max_features='log2'`, showing that random feature subsampling at each split strongly improves generalization of a single decision tree on this 30-feature dataset.
- Notice also the slight gap between CV accuracy (~`0.942`) and held-out test accuracy (~`0.919`), illustrating why evaluating on an untouched test split is essential to detect mild selection bias against the CV folds.

---

## Deliverable D4 — Multi-Seed Experimental Evaluation (Part V)

### Part A — 8-Factor Sensitivity & Variant Study (Rosenbrock 2D)

Baseline configuration: `dim=2`, bounds `[-5, 5]`, `pop_size=40`, `generations=50`, `Pc=0.85`, `Pm=0.10`, `Tournament(3)`, `SBX(15)`, `Gaussian(0.05)`, `Elitist(0.05)`, **15 independent seeds**.

#### Factor 1: Population Size

| Configuration | Runs | Best | Mean ± Std | Median | Gens (Mean ± Std) | Time s (Mean ± Std) |
| --- | --- | --- | --- | --- | --- | --- |
| Pop 20 | 15 | 0.04476 | 1.521 ± 2.65 | 0.5781 | 50.0 ± 0.0 | 0.399 ± 0.044 |
| Pop 40 | 15 | 0.001166 | 0.311 ± 0.258 | 0.2189 | 50.0 ± 0.0 | 0.747 ± 0.036 |
| Pop 80 | 15 | 3.664e-06 | 0.1383 ± 0.23 | 0.0259 | 50.0 ± 0.0 | 1.381 ± 0.075 |

- Wilcoxon signed-rank test: **Pop 80 vs Pop 20** → `statistic = 8, p = 0.001526` (**significant**).
- Figures: [f1_population_size_convergence.png](../figures/f1_population_size_convergence.png), [f1_population_size_boxplot.png](../figures/f1_population_size_boxplot.png).
- *Discussion:* Doubling population size repeatedly cuts mean error sharply (`1.521 → 0.311 → 0.1383`) and reduces variance, at a roughly linear runtime cost.

#### Factor 2: Crossover Probability ($P_c$)

| Configuration | Runs | Best | Mean ± Std | Median | Gens (Mean ± Std) | Time s (Mean ± Std) |
| --- | --- | --- | --- | --- | --- | --- |
| Pc = 0.60 | 15 | 0.0005012 | 0.3695 ± 0.394 | 0.2082 | 50.0 ± 0.0 | 0.620 ± 0.029 |
| Pc = 0.85 | 15 | 0.001166 | 0.311 ± 0.258 | 0.2189 | 50.0 ± 0.0 | 0.634 ± 0.018 |
| Pc = 0.95 | 15 | 0.001986 | 0.3427 ± 0.362 | 0.2259 | 50.0 ± 0.0 | 0.653 ± 0.042 |

- Figures: [f2_crossover_prob_convergence.png](../figures/f2_crossover_prob_convergence.png), [f2_crossover_prob_boxplot.png](../figures/f2_crossover_prob_boxplot.png).
- *Discussion:* `Pc = 0.85` produced the lowest mean and standard deviation, balancing recombination with preserving good parent solutions intact.

#### Factor 3: Mutation Probability ($P_m$)

| Configuration | Runs | Best | Mean ± Std | Median | Gens (Mean ± Std) | Time s (Mean ± Std) |
| --- | --- | --- | --- | --- | --- | --- |
| Pm = 0.01 | 15 | 0.0008877 | 0.4618 ± 0.363 | 0.424 | 50.0 ± 0.0 | 0.635 ± 0.018 |
| Pm = 0.10 | 15 | 0.001166 | 0.311 ± 0.258 | 0.2189 | 50.0 ± 0.0 | 0.633 ± 0.015 |
| Pm = 0.30 | 15 | 5.183e-06 | 0.0386 ± 0.059 | 0.01086 | 50.0 ± 0.0 | 0.633 ± 0.013 |

- Figures: [f3_mutation_prob_convergence.png](../figures/f3_mutation_prob_convergence.png), [f3_mutation_prob_boxplot.png](../figures/f3_mutation_prob_boxplot.png).
- *Discussion:* Because Rosenbrock only has 2 genes and `GaussianMutation(sigma=0.05)` performs small local perturbations, higher per-gene mutation (`0.30`) dramatically accelerates sliding along the narrow curved valley (`0.4618 → 0.0386`) without disrupting good solutions.

#### Factor 4: Selection Strategy

| Configuration | Runs | Best | Mean ± Std | Median | Gens (Mean ± Std) | Time s (Mean ± Std) |
| --- | --- | --- | --- | --- | --- | --- |
| Roulette | 15 | 1.617e-06 | 0.09189 ± 0.163 | 0.009824 | 50.0 ± 0.0 | 0.575 ± 0.041 |
| SUS | 15 | 4.652e-06 | 0.1315 ± 0.158 | 0.09568 | 50.0 ± 0.0 | 0.558 ± 0.007 |
| Rank | 15 | 0.0005135 | 0.2856 ± 0.249 | 0.196 | 50.0 ± 0.0 | 0.561 ± 0.008 |
| Tournament(3) | 15 | 0.001166 | 0.311 ± 0.258 | 0.2189 | 50.0 ± 0.0 | 0.636 ± 0.013 |

- Wilcoxon signed-rank test: **Tournament(3) vs Roulette** → `statistic = 0, p = 6.104e-05` (**significant**).
- Figures: [f4_selection_convergence.png](../figures/f4_selection_convergence.png), [f4_selection_boxplot.png](../figures/f4_selection_boxplot.png).
- *Discussion:* On Rosenbrock with 50 generations, fitness-proportionate methods (`Roulette`, `SUS`) outperformed `Rank` and `Tournament(3)` because shifting/negating raw fitness amplified the advantage of individuals inside the flat curved valley over far-away poor individuals.

#### Factor 5: Crossover Operator (Real-Valued)

| Configuration | Runs | Best | Mean ± Std | Median | Gens (Mean ± Std) | Time s (Mean ± Std) |
| --- | --- | --- | --- | --- | --- | --- |
| SBX | 15 | 0.001166 | 0.311 ± 0.258 | 0.2189 | 50.0 ± 0.0 | 0.637 ± 0.015 |
| BLX-alpha | 15 | 3.601e-10 | 0.08437 ± 0.118 | 0.01864 | 50.0 ± 0.0 | 0.620 ± 0.010 |
| Arithmetic | 15 | 5.841e-07 | 0.1453 ± 0.202 | 0.06047 | 50.0 ± 0.0 | 0.595 ± 0.004 |

- Wilcoxon signed-rank test: **SBX vs Arithmetic** → `statistic = 30, p = 0.0946` (not significant).
- Figures: [f5_crossover_convergence.png](../figures/f5_crossover_convergence.png), [f5_crossover_boxplot.png](../figures/f5_crossover_boxplot.png).
- *Discussion:* `BLX-alpha` achieved the lowest mean (`0.08437`) and an outstanding best value (`3.6e-10`), because sampling slightly outside the parent interval helps traverse the diagonal Rosenbrock valley more easily than strict interpolation (`Arithmetic`) or tightly concentrated `SBX(eta_c=15)`.

#### Factor 6: Replacement Strategy

| Configuration | Runs | Best | Mean ± Std | Median | Gens (Mean ± Std) | Time s (Mean ± Std) |
| --- | --- | --- | --- | --- | --- | --- |
| Generational | 15 | 0.002434 | 0.4263 ± 0.376 | 0.4351 | 50.0 ± 0.0 | 0.628 ± 0.010 |
| Elitist(0.05) | 15 | 0.001166 | 0.311 ± 0.258 | 0.2189 | 50.0 ± 0.0 | 0.630 ± 0.015 |
| SteadyState(2) | 15 | 0.002604 | 0.8719 ± 1.12 | 0.618 | 50.0 ± 0.0 | 0.137 ± 0.001 |

- Wilcoxon signed-rank test: **Elitist(0.05) vs Generational** → `statistic = 34, p = 0.1514` (not significant).
- Figures: [f6_replacement_convergence.png](../figures/f6_replacement_convergence.png), [f6_replacement_boxplot.png](../figures/f6_replacement_boxplot.png).
- *Discussion:* `Elitist(0.05)` had the best mean and lowest variance. `SteadyState(2)` ran ~4.6× faster per generation count because it only creates and evaluates 2 offspring per generation (100 total offspring vs. 2000 for generational/elitist), which explains its higher error under an equal-generation budget.

#### Factor 7: Elitism Rate

| Configuration | Runs | Best | Mean ± Std | Median | Gens (Mean ± Std) | Time s (Mean ± Std) |
| --- | --- | --- | --- | --- | --- | --- |
| E = 0.00 | 15 | 0.001021 | 0.4092 ± 0.388 | 0.3625 | 50.0 ± 0.0 | 0.634 ± 0.010 |
| E = 0.02 | 15 | 0.0008968 | 0.4124 ± 0.391 | 0.4272 | 50.0 ± 0.0 | 0.627 ± 0.007 |
| E = 0.05 | 15 | 0.001166 | 0.311 ± 0.258 | 0.2189 | 50.0 ± 0.0 | 0.631 ± 0.014 |
| E = 0.15 | 15 | 1.945e-06 | 0.3453 ± 0.362 | 0.1664 | 50.0 ± 0.0 | 0.629 ± 0.007 |

- Figures: [f7_elitism_rate_convergence.png](../figures/f7_elitism_rate_convergence.png), [f7_elitism_rate_boxplot.png](../figures/f7_elitism_rate_boxplot.png).
- *Discussion:* Moderate elitism (`E = 0.05`) achieved the best stability (lowest mean `0.311` and std `0.258`). Higher elitism (`0.15`) achieved a sharper single best run (`1.945e-06`) but slightly worse mean and variance than `0.05`.

#### Factor 8: Comparison of All 5 GA Variants (Rosenbrock 2D)

| Configuration | Runs | Best | Mean ± Std | Median | Gens (Mean ± Std) | Time s (Mean ± Std) |
| --- | --- | --- | --- | --- | --- | --- |
| Simple GA | 15 | 0.002434 | 0.4263 ± 0.376 | 0.4351 | 50.0 ± 0.0 | 0.630 ± 0.011 |
| Elitist GA | 15 | 0.001166 | 0.311 ± 0.258 | 0.2189 | 50.0 ± 0.0 | 0.642 ± 0.032 |
| Steady-State GA | 15 | 0.002604 | 0.8719 ± 1.12 | 0.618 | 50.0 ± 0.0 | 0.144 ± 0.009 |
| Adaptive GA | 15 | 0.0002422 | 0.2418 ± 0.361 | 0.1287 | 50.0 ± 0.0 | 0.639 ± 0.018 |
| Memetic GA | 15 | 1.523e-06 | 0.1379 ± 0.28 | 0.01026 | 50.0 ± 0.0 | 0.817 ± 0.052 |

Wilcoxon signed-rank tests:
- **Elitist GA vs Simple GA**: `statistic = 34, p = 0.1514` (not significant)
- **Adaptive GA vs Elitist GA**: `statistic = 41, p = 0.3028` (not significant)
- **Memetic GA vs Elitist GA**: `statistic = 18, p = 0.01508` (**significant**)

Figures:
- [f8_variants_rosenbrock_convergence.png](../figures/f8_variants_rosenbrock_convergence.png)
- [f8_variants_rosenbrock_boxplot.png](../figures/f8_variants_rosenbrock_boxplot.png)
- [f8_adaptive_dynamics_rosenbrock.png](../figures/f8_adaptive_dynamics_rosenbrock.png)

**Comparison vs. classical solver (`scipy.optimize.minimize`, BFGS):**
- **BFGS**: `f(x) = 2.0243e-11` at `[0.999996, 0.999991]`
- **Best Memetic GA**: `f(x) = 1.5227e-06` at `[1.001233, 1.002462]`

*Discussion:* For a smooth differentiable 2D problem, gradient-based BFGS achieves machine-scale precision effortlessly. Among derivative-free evolutionary variants, performance improved cleanly in order: `Steady-State (0.8719) → Simple (0.4263) → Elitist (0.311) → Adaptive (0.2418) → Memetic (0.1379)`, with Memetic GA achieving a statistically significant gain over Elitist GA (`p = 0.01508`) for only ~27% extra runtime (`0.642 → 0.817 s`).

---

### Part B — Multi-Seed Study on Application C2 (Hyperparameter Optimization)

#### Crossover Operator Comparison (`IntegerChromosome`, 15 seeds)

| Configuration | Runs | Best | Mean ± Std | Median | Gens (Mean ± Std) | Time s (Mean ± Std) |
| --- | --- | --- | --- | --- | --- | --- |
| One-Point | 15 | 0.05055 | 0.05685 ± 0.00298 | 0.05714 | 10.0 ± 0.0 | 3.993 ± 0.558 |
| Two-Point | 15 | 0.05055 | 0.05773 ± 0.00394 | 0.05934 | 10.0 ± 0.0 | 3.005 ± 0.669 |
| Uniform | 15 | 0.05275 | 0.05875 ± 0.00337 | 0.05934 | 10.0 ± 0.0 | 2.588 ± 0.623 |

- Wilcoxon signed-rank test: **Uniform vs One-Point** → `statistic = 18, p = 0.1637` (not significant).
- Figures: [c2_crossover_convergence.png](../figures/c2_crossover_convergence.png), [c2_crossover_boxplot.png](../figures/c2_crossover_boxplot.png).

#### All 5 GA Variants on Application C2 (15 seeds)

| Configuration | Runs | Best | Mean ± Std | Median | Gens (Mean ± Std) | Time s (Mean ± Std) |
| --- | --- | --- | --- | --- | --- | --- |
| Simple GA | 15 | 0.05495 | 0.05993 ± 0.00316 | 0.05934 | 10.0 ± 0.0 | 2.499 ± 0.639 |
| Elitist GA | 15 | 0.05275 | 0.05875 ± 0.00337 | 0.05934 | 10.0 ± 0.0 | 0.040 ± 0.002* |
| Steady-State GA | 15 | 0.05495 | 0.06125 ± 0.0037 | 0.06154 | 10.0 ± 0.0 | 0.570 ± 0.143 |
| Adaptive GA | 15 | 0.05055 | 0.05788 ± 0.00368 | 0.05934 | 10.0 ± 0.0 | 1.635 ± 0.864 |
| Memetic GA | 15 | 0.05275 | 0.05729 ± 0.00316 | 0.05714 | 10.0 ± 0.0 | 2.055 ± 0.448 |

*\*Note on timing: `Elitist GA` ran right after `Uniform` with the exact same configuration and seeds, so it hit `problem._cache` on nearly every evaluation (`0.040 s` vs. `2.588 s` uncached in the table above).*

Wilcoxon signed-rank tests:
- **Elitist GA vs Simple GA**: `statistic = 12.5, p = 0.2274` (not significant)
- **Adaptive GA vs Elitist GA**: `statistic = 9.5, p = 0.2258` (not significant)
- **Memetic GA vs Elitist GA**: `statistic = 0, p = 0.02314` (**significant**)

Figures:
- [c2_variants_convergence.png](../figures/c2_variants_convergence.png)
- [c2_variants_boxplot.png](../figures/c2_variants_boxplot.png)
- [c2_adaptive_dynamics.png](../figures/c2_adaptive_dynamics.png)

*Discussion:* The exact same variant ranking emerged on C2 as on Rosenbrock: `Memetic GA` achieved the lowest mean CV error (`0.05729`, significantly better than `Elitist GA`, `p = 0.02314`), followed by `Adaptive GA` (`0.05788`, achieving the best single CV error `0.05055` = `94.95%` accuracy), `Elitist GA` (`0.05875`), `Simple GA` (`0.05993`), and `Steady-State GA` (`0.06125`).
