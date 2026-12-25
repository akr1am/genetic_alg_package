# Team Presentation & Code Ownership Guide (P1 – P5)

This guide splits the entire project across **5 presenters** matched to Python proficiency (`P1 = 1/5`, `P2 = 2/5`, `P3 = 2/5`, `P4 = 4/5`, `P5 = 5/5`). Every source file (all **27 files**) starts with an `# OWNER: P<x>` header banner matching the table below, plus plain-English comments explaining what the code does.

---

## 1. Full 5-Person Ownership Table (27 Files, Zero Overlap)

| Member | Python Level | Role Title                                                          | Project Brief Landmarks                                                                        | Assigned Files                                                                                                                                            |
| ------ | ------------ | ------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **P1** | 1/5          | OOP Architecture, Chromosomes & Core Data Structures                | Sections 1–3, Task 1 & 2, Deliverable D1 (UML, Q1.1–Q1.5, Q2.1–Q2.5)                           | `chromosomes/base.py`, `binary.py`, `real.py`, `integer.py`, `permutation.py`, `core/individual.py`, `core/population.py`, `core/result.py` (8 files)     |
| **P2** | 2/5          | Selection, Replacement & Stopping Criteria                          | Task 3A, Task 3D, Task 4 Step 9, Figure 2, Figure 4 right, Q3.1, Q3.2, Q3.6, Q4.6              | `operators/base.py`, `operators/selection.py`, `operators/replacement.py`, `core/stopping.py` (4 files)                                                   |
| **P3** | 2/5          | Crossover & Mutation Operators                                      | Task 3B, Task 3C, Figure 3, Figure 4 left, Q2.3, Q2.4, Q3.3–Q3.5, Q3.7                         | `operators/crossover.py`, `operators/mutation.py` (2 files)                                                                                               |
| **P4** | 4/5          | Optimization Problems, Primary Study C2, Statistics & Visualization | Part IV (D1, D2, C1, **C2**), Part V, Figure 6, Deliverables D3 & D4                           | `problems/base.py`, `rosenbrock.py`, `tsp.py`, `feature_selection.py`, `hyperparameter_opt.py`, `utils/statistics.py`, `utils/visualization.py` (7 files) |
| **P5** | 5/5          | Core GA Engine, 5 Variants, Experiments & Live Demo                 | Part II (Task 4, 10-Step Pipeline), Part III (5 Variants, Figure 5), Section 10, D5, Q4.1–Q4.5 | `core/engine.py`, `core/adaptive.py`, `operators/localSearch.py`, `variants.py`, `demo.py`, `experiments/run_experiments.py` (6 files)                    |

---

## 2. Recommended Presentation Order (12–15 Minutes)

1. **P1 (~2.5 min)** — Problem motivation, overall OOP architecture & UML diagram, 4 chromosome representations, `Individual`/`Population`/`OptimizationResult`.
2. **P2 (~2 min)** — Operator contracts (ABCs), 4 selection methods (Figure 2), 3 replacement strategies, decoupled stopping criteria.
3. **P3 (~2 min)** — 8 crossover operators (Figure 3) and 7 mutation operators (Figure 4), why each representation needs matching operators.
4. **P5 (~3.5 min)** — The generic 10-step `GeneticAlgorithm` engine, the 5 GA variants (Factory + Strategy Pattern, Figure 5), and **LIVE run of `python demo.py`** across all 4 representations!
5. **P4 (~3.5 min)** — The 4 problems, deep dive on **Application C2** (5-gene `IntegerChromosome`, anti-leakage holdout + 5-fold CV), baseline vs. GA-tuned results, 8-factor plots (Figure 6), and Wilcoxon $p$-values.
6. **All / P5 (~1 min)** — Wrap-up, 121 passing pytest tests, and Q&A defense.

---

## 3. Ready-to-Send Teammate Study Sheets

> Copy-paste each member's section directly to them! Every file mentioned below has `# OWNER: P<x>` at line 1 and step-by-step comments inside.

---

### Message for P1 (1/5 Python) — Architecture & Chromosomes

**Your mission:** Open the presentation by explaining _how the project is organized_ and _how solutions are stored_. No heavy math or complex loops — it's all clean OOP blueprints and data validation!

- **Brief pages to look at:** Page 1 (Figure 1), Page 2 (Task 1 Blueprint), Page 3 (Task 2 Table + Q1.1–Q1.5, Q2.1–Q2.5).
- **Your files** (all marked `# OWNER: P1`):
  - `ga_framework/chromosomes/base.py`, `binary.py`, `real.py`, `integer.py`, `permutation.py`
  - `ga_framework/core/individual.py`, `population.py`, `result.py`
  - Plus the UML diagram in `docs/D1_architecture.md`.
- **Your 5 talking points:**
  1. Our main goal (Figure 1): separate the **problem-independent GA engine** from **problem-specific plugins** so one engine solves everything.
  2. We use Python's `ABC` + `@abstractmethod` as **blueprints (contracts)**. `Chromosome` cannot be instantiated directly; every subclass must implement `copy()` and `validate()`.
  3. We built all **4 chromosome representations** required in Task 2:
     - `Binary` (`0` or `1`, e.g. Feature Selection)
     - `Real` (floats inside `[lower, upper]`, e.g. Rosenbrock)
     - `Integer` (whole numbers inside `[lower, upper]`, e.g. ML Hyperparameters C2)
     - `Permutation` (`0..N-1` with no duplicates, e.g. TSP)
  4. All gene arrays are locked with `flags.writeable = False` so no operator can secretly corrupt a chromosome.
  5. `Individual` pairs a `Chromosome` with its `fitness` score (`None` = not evaluated yet); `Population` holds a generation of individuals and computes `best`, `worst`, `mean`, `median`, `std`; `OptimizationResult` (`@dataclass`) returns the final answer and full convergence history.
- **Likely jury questions & short answers:**
  - _What does `@property` do?_ It lets you read `chrom.genes` like a normal variable while stopping outsiders from overwriting it.
  - _Why is `fitness` stored in `Individual` instead of inside `Chromosome`?_ So the same chromosome structure can be evaluated by different problems without mixing problem scores into the data representation.
  - _How do you add a 5th chromosome type?_ Create a new subclass of `Chromosome`, write `copy()` and `validate()`, and plug it in — no engine edits needed (Open/Closed Principle).

---

### Message for P2 (2/5 Python) — Selection, Replacement & Stopping Criteria

**Your mission:** Explain _who gets to reproduce_ (Selection), _who survives to the next generation_ (Replacement), and _when the algorithm stops_ (Stopping Criteria).

- **Brief pages to look at:** Page 3–4 (Task 3A + Figure 2), Page 5 (Task 3D + Figure 4 right), Page 6 (Step 9 + Q4.6).
- **Your files** (all marked `# OWNER: P2`):
  - `ga_framework/operators/base.py`
  - `ga_framework/operators/selection.py`
  - `ga_framework/operators/replacement.py`
  - `ga_framework/core/stopping.py`
- **Your 5 talking points:**
  1. `operators/base.py` defines the 4 abstract operator interfaces (`SelectionOperator`, `CrossoverOperator`, `MutationOperator`, `ReplacementStrategy`) and converts raw fitness into selection probabilities — negating scores when minimizing so smaller error gets higher probability.
  2. **4 Selection methods** control _selection pressure_:
     - **Roulette Wheel:** pie chart proportional to fitness (high variance; one great solution can dominate).
     - **SUS:** same pie chart, **one spin** with $N$ equally spaced pointers (fairer, lower variance).
     - **Rank:** sorts worst→best and assigns probabilities by rank `1..N` (prevents early takeover).
     - **Tournament($k$):** picks $k$ random candidates and keeps the winner (larger $k$ = higher pressure).
  3. **3 Replacement strategies:**
     - **Generational:** replaces everyone with offspring (can lose the best solution).
     - **Elitist($E$):** copies top $E\%$ parents unchanged → guarantees best fitness _never gets worse_.
     - **Steady-State($k$):** replaces only the $k$ worst parents per step (faster per generation).
  4. **3 Decoupled Stopping Criteria:** `MaxCriterion` (fixed generation cap), `TargetFitness` (stops once target score is hit), and `StagnationCriterion` (stops early if no improvement > `tol` for `patience` generations).
  5. Every stateful stopping rule has `reset()` so running 15 seeds in a row stays 100% reproducible.
- **Likely jury questions & short answers:**
  - _Why did `find_probability` negate fitness when `minimize=True`?_ Because probability weights must give _better_ solutions larger slices; negating flips "smaller is better" into "larger is better", and subtracting `min` prevents negative numbers.
  - _What happens if tournament size `k` is too big?_ Too much selection pressure → population loses diversity and gets stuck in a local optimum (premature convergence).
  - _Why is `StoppingCriterion` a separate class?_ So we can swap stopping rules without touching the `while` loop inside `GeneticAlgorithm` (Q4.6).

---

### Message for P3 (2/5 Python) — Crossover & Mutation Operators

**Your mission:** Explain _how new candidate solutions are created_ safely for every chromosome type — without breaking validity constraints!

- **Brief pages to look at:** Page 4 (Task 3B + Figure 3), Page 5 (Task 3C + Table + Figure 4 left), Q2.3, Q2.4, Q3.3–Q3.5, Q3.7.
- **Your files** (all marked `# OWNER: P3`):
  - `ga_framework/operators/crossover.py`
  - `ga_framework/operators/mutation.py`
- **Your 5 talking points:**
  1. Different chromosome types need **different operators** — every crossover and mutation validates parent types with `isinstance(...)` and raises `TypeError` immediately if mismatched (Q3.7).
  2. **Binary & Integer Crossovers:** `OnePoint` (1 cut, swaps tails), `TwoPoint` (2 cuts, swaps middle), `Uniform` (flips a 50/50 coin per gene — zero positional bias, great for independent ML hyperparameters in C2).
  3. **Real-Valued Crossovers:** `Arithmetic` (weighted average strictly between parents), `BLX-α` (samples slightly outside parent range — beat SBX on Rosenbrock!), and `SBX` (mimics binary crossover on continuous numbers using spread factor $\eta_c$). Outputs are clipped to `[lower, upper]`.
  4. **Permutation Crossovers (TSP):** Standard 1-point crossover **corrupts tours** by duplicating/skipping cities (Q2.3). Instead we use **OX (Order Crossover)** (copies a slice, fills remaining slots in parent 2's circular order) and **PMX (Partially Mapped Crossover)** (copies a slice and resolves conflicts using a position mapping).
  5. **7 Mutation Operators:** `BitFlip` (Binary), `RandomResetting` (Integer), `Swap` and `Insertion` (Permutation — never duplicate cities), and `Gaussian`, `Polynomial`, `Uniform` (Real — always clipped inside bounds).
- **Likely jury questions & short answers:**
  - _What happens if someone passes a `PermutationChromosome` to `OnePointCrossover`?_ It raises a `TypeError` before doing anything, because 1-point would duplicate cities and violate the permutation bijection.
  - _What is the difference between `eta_c` large vs. small in SBX?_ Large `eta_c` keeps children close to parents (exploitation); small `eta_c` spreads them farther away (exploration).
  - _Why do we need mutation at all?_ Crossover only recombines existing genes; mutation brings back lost values and helps escape local optima.

---

### Message for P4 (4/5 Python) — Problems, Application C2, Statistics & Visualization

**Your mission:** Present the **real-world applications** (especially our primary ML study **Application C2: Hyperparameter Optimization**) and the **statistical evidence & graphs** proving what worked.

- **Brief pages to look at:** Pages 7–8 (Part IV Applications + Part V Protocol + Figure 6), Page 9 (Deliverables D3 & D4).
- **Your files** (all marked `# OWNER: P4`):
  - `ga_framework/problems/base.py`, `rosenbrock.py`, `tsp.py`, `feature_selection.py`, `hyperparameter_opt.py`
  - `ga_framework/utils/statistics.py`, `ga_framework/utils/visualization.py`
  - Plus `docs/D3_D4_report.md`, `results/*.csv`, and `figures/*.png`.
- **Your 5 talking points:**
  1. All 4 problems implement the same 2-method `Problem` contract (`create_random_chromosome` and `evaluate`): Rosenbrock (D1), TSP with vectorized `np.roll` tour length (D2), Feature Selection with static size penalty `error + λ * (k/n)` (C1), and **Decision Tree Hyperparameter Tuning (C2)** (our primary D3 study).
  2. **Application C2 encoding (`IntegerChromosome`, length 5):** `max_depth` `[1,20]`, `min_samples_split` `[2,20]`, `min_samples_leaf` `[1,15]`, `criterion` (`gini`/`entropy`/`log_loss`), `max_features` (`None`/`sqrt`/`log2`).
  3. **Strict Anti-Leakage Design:** Breast Cancer dataset (`569` rows) is split once 80/20 stratified. Evolution optimizes **5-fold CV error on the training set only**; the `114`-row test set is untouched until after evolution finishes! Repeated evaluations hit a `bytes` cache (`self._cache`).
  4. **C2 Key Result:** Default `DecisionTreeClassifier` gets **91.65% CV / 91.23% test**. Every GA variant beat it on both mean CV (**93.88%–94.27%**, best **94.95%**) and mean held-out test (**91.75%–92.69%**, best **94.74%**). Every variant independently converged on `criterion='gini'` and `max_features='log2'`.
  5. **Part V Statistics & Plots:** Across **15 seeds** per config, `statistics.py` runs `run_comparison`, aligns early-stopped histories, computes Best/Mean/Median/Std/Time, runs **Wilcoxon signed-rank tests**, and exports CSV/Markdown tables. `visualization.py` creates the ±1σ convergence bands (Figure 6), boxplots, adaptive dynamics (Figure 5), and 2D TSP plot. Highlight that **Memetic GA beat Elitist GA significantly on both Rosenbrock (`p = 0.01508`) and C2 (`p = 0.02314`)**.
- **Likely jury questions & short answers:**
  - _Why did you hold out a 20% test set on top of 5-fold CV?_ To prevent data leakage / overfitting to the CV folds — our slight CV-vs-test gap (`94.2%` vs `91.9%`) shows why an untouched test split matters.
  - _Why Wilcoxon instead of a t-test?_ GA final fitness values are often skewed (not normally distributed), and paired Wilcoxon compares the exact same 15 random seeds fairly without assuming normality.
  - _Why did `Elitist GA` show `0.040 s` in the C2 variants table?_ Because it ran immediately after `Uniform` crossover with the exact same configuration and seeds, so nearly every evaluation hit `problem._cache` (we note this transparently in `docs/D3_D4_report.md`).
  - _How did GA compare to `scipy.optimize.minimize` (BFGS) on Rosenbrock?_ BFGS reached `2.02e-11` vs. best Memetic GA `1.52e-6` — expected since BFGS uses gradients on a smooth 2D function, whereas GA is gradient-free and works on discrete/combinatorial problems like TSP and C2.

---

### Message for P5 (5/5 Python) — Core GA Engine, 5 Variants, Experiments & Live Demo

**Your mission:** Tie everything together with the **immutable `GeneticAlgorithm` engine**, the **5 GA variants** (including Adaptive & Memetic), the **automated experiment runner**, and run the **live 4-problem demo**!

- **Brief pages to look at:** Pages 5–7 (Task 4, 10-Step Pipeline, Part III Variants 1–5 + Figure 5), Page 9 (Section 10 Live Demo), Q1.4, Q4.1–Q4.5.
- **Your files** (all marked `# OWNER: P5`):
  - `ga_framework/core/engine.py`
  - `ga_framework/core/adaptive.py`
  - `ga_framework/operators/localSearch.py`
  - `ga_framework/variants.py`
  - `demo.py`
  - `experiments/run_experiments.py`
- **Your 5 talking points:**
  1. `GeneticAlgorithm` implements the exact **10-step evolutionary pipeline** (clearly numbered in `engine.py`!) using **Dependency Injection** — zero problem-specific code, zero `if isinstance(problem, ...)` branches.
  2. **Reproducibility & Efficiency:** Uses one local `np.random.default_rng(self.seed)` (no global RNG state), resets stateful helpers before each run, and skips re-evaluating untouched clones (reuses parent fitness when neither crossover nor mutation changed the genes).
  3. **Variant 4 — Adaptive GA (`adaptive.py`):** Tracks `current_std / initial_std` as a diversity ratio in `[0, 1]`. When diversity drops (stagnation), it **raises `Pm`** (to escape local optima) and **lowers `Pc`**; records `history_pc` and `history_pm` for Figure 5 plots.
  4. **Variant 5 — Memetic GA (`localSearch.py`):** Runs Lamarckian local refinement on the best individual after replacement — `TwoOptLocalSearch` (segment reversal for TSP), `HillClimbingLocalSearch` (Gaussian steps for Real), and `IntegerHillClimbingLocalSearch` (`±1` discrete steps for C2).
  5. **Factory + Strategy Pattern (`variants.py`)** builds all 5 variants (`simple_ga`, `elitist_ga`, `steady_state_ga`, `adaptive_ga`, `memetic_ga`) without creating 5 redundant subclasses — directly proving **composition over inheritance (Q1.4)**. Then run **`python demo.py`** live!
- **Likely jury questions & short answers:**
  - _Why factory functions instead of 5 subclasses inheriting from `GeneticAlgorithm`?_ All 5 variants share the exact same evolutionary loop; only injected strategy objects differ. Factory functions demonstrate composition over inheritance cleanly without subclass boilerplate.
  - _Why did you apply `local_search` and `rate_adapter` AFTER replacing `population`?_ So local search refines the _new_ generation's best individual (not one about to be overwritten) and adaptive rates reflect the _new_ generation's diversity.
  - _Why are `rate_adapter` and `local_search` optional (`= None`)?_ So Variants 1–3 don't need them, and legacy callers only passing the core 6 arguments still work seamlessly.

---

## 4. P5 Backup Cheat Sheet (Quick Commands & Numbers During Defense)

```powershell
# Run all 121 unit & integration tests
.\.venv\Scripts\python.exe -m pytest -p no:cacheprovider -q

# Live 4-problem demo (~30 s) — saves figures/demo_tsp_tour.png
.\.venv\Scripts\python.exe demo.py
```

**Numbers to keep handy:**

- **Tests:** `121 passed`, 0 failures, 0 warnings.
- **Total source files:** 27 (P1: 8, P2: 4, P3: 2, P4: 7, P5: 6).
- **Experiments:** 15 independent seeds × 8 factors on Rosenbrock 2D + crossover & 5 variants on C2 (`10` CSVs + `23` PNG figures).
- **Variant ranking (consistent on BOTH Rosenbrock & C2!):** `Memetic > Adaptive > Elitist > Simple > Steady-State`.
  - Rosenbrock mean error: `0.1379 < 0.2418 < 0.3110 < 0.4263 < 0.8719` (Memetic vs Elitist `p = 0.01508`).
  - C2 mean CV error: `0.05729 < 0.05788 < 0.05875 < 0.05993 < 0.06125` (Memetic vs Elitist `p = 0.02314`).
- **C2 Baseline vs. Best GA:** Default DT `91.65%` CV / `91.23%` test → GA up to **`94.95%` CV / `94.74%` test**.
