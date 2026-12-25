# Deliverable D1 — Software Architecture & OOP Design

## 1. Architecture Overview

The framework separates **problem-independent evolutionary logic** (`GeneticAlgorithm`) from **problem-specific representations, operators, stopping criteria, adaptation, and local search** using **Abstract Base Classes (`abc.ABC`)**, the **Strategy Pattern**, and **Dependency Injection**.

Switching from continuous optimization (`RosenbrockProblem`) to feature selection (`FeatureSelectionProblem`), routing (`TSPProblem`), or ML hyperparameter tuning (`HyperparameterOptimizationProblem`) requires **zero modifications** inside `ga_framework/core/engine.py`.

---

## 2. UML Class Diagram

```mermaid
classDiagram
    %% Core
    class GeneticAlgorithm {
        +problem: Problem
        +selection: SelectionOperator
        +crossover: CrossoverOperator
        +mutation: MutationOperator
        +replacement: ReplacementStrategy
        +stopping_criterion: StoppingCriterion
        +rate_adapter: AdaptiveRateController
        +local_search: LocalSearchOperator
        +population_size: int
        +crossover_prob: float
        +mutation_prob: float
        +minimize: bool
        +seed: int
        +run() OptimizationResult
    }

    class Individual {
        +chromosome: Chromosome
        +fitness: float
        +is_evaluated: bool
        +copy() Individual
    }

    class Population {
        +individuals: list~Individual~
        +best(minimize) Individual
        +worst(minimize) Individual
        +mean_fitness() float
        +median_fitness() float
        +std_fitness() float
    }

    class OptimizationResult {
        +best_individual: Individual
        +best_fitness: float
        +generations_run: int
        +elapsed_time: float
        +history_best: list~float~
        +history_mean: list~float~
        +history_median: list~float~
        +history_std: list~float~
        +history_diversity: list~float~
        +history_pc: list~float~
        +history_pm: list~float~
    }

    class AdaptiveRateController {
        +pc_min: float
        +pc_max: float
        +pm_min: float
        +pm_max: float
        +reset()
        +update(population) tuple~float, float~
    }

    class StoppingCriterion {
        <<abstract>>
        +should_stop(generation, population, minimize)* bool
        +reset()
    }
    class MaxCriterion
    class TargetFitness
    class StagnationCriterion
    StoppingCriterion <|-- MaxCriterion
    StoppingCriterion <|-- TargetFitness
    StoppingCriterion <|-- StagnationCriterion

    %% Chromosomes
    class Chromosome {
        <<abstract>>
        +genes: np.ndarray
        +length: int
        +copy()* Chromosome
        +validate()*
    }
    class BinaryChromosome
    class RealChromosome
    class IntegerChromosome
    class PermutationChromosome
    Chromosome <|-- BinaryChromosome
    Chromosome <|-- RealChromosome
    Chromosome <|-- IntegerChromosome
    Chromosome <|-- PermutationChromosome

    %% Problems
    class Problem {
        <<abstract>>
        +create_random_chromosome(rng)* Chromosome
        +evaluate(chromosome)* float
    }
    class RosenbrockProblem
    class FeatureSelectionProblem
    class TSPProblem
    class HyperparameterOptimizationProblem
    Problem <|-- RosenbrockProblem
    Problem <|-- FeatureSelectionProblem
    Problem <|-- TSPProblem
    Problem <|-- HyperparameterOptimizationProblem

    %% Operators
    class SelectionOperator {
        <<abstract>>
        +select(population, num_parents, rng, minimize)* list~Individual~
    }
    SelectionOperator <|-- RouletteWheelSelection
    SelectionOperator <|-- SUSSelection
    SelectionOperator <|-- RankSelection
    SelectionOperator <|-- TournamentSelection

    class CrossoverOperator {
        <<abstract>>
        +crossover(parent1, parent2, rng)* tuple~Chromosome, Chromosome~
    }
    CrossoverOperator <|-- OnePointCrossover
    CrossoverOperator <|-- TwoPointCrossover
    CrossoverOperator <|-- UniformCrossover
    CrossoverOperator <|-- ArithmeticCrossover
    CrossoverOperator <|-- BLXAlphaCrossover
    CrossoverOperator <|-- SBXCrossover
    CrossoverOperator <|-- OXCrossover
    CrossoverOperator <|-- PMXCrossover

    class MutationOperator {
        <<abstract>>
        +mutate(chromosome, rng, mutation_prob)* Chromosome
    }
    MutationOperator <|-- BitFlipMutation
    MutationOperator <|-- RandomResettingMutation
    MutationOperator <|-- GaussianMutation
    MutationOperator <|-- PolynomialMutation
    MutationOperator <|-- UniformMutation
    MutationOperator <|-- SwapMutation
    MutationOperator <|-- InsertionMutation

    class ReplacementStrategy {
        <<abstract>>
        +replace(population, offspring, minimize)* list~Individual~
    }
    ReplacementStrategy <|-- GenerationalReplacement
    ReplacementStrategy <|-- ElitistReplacement
    ReplacementStrategy <|-- SteadyStateReplacement

    class LocalSearchOperator {
        <<abstract>>
        +refine(individual, problem, rng, minimize)* Individual
    }
    LocalSearchOperator <|-- TwoOptLocalSearch
    LocalSearchOperator <|-- HillClimbingLocalSearch
    LocalSearchOperator <|-- IntegerHillClimbingLocalSearch

    %% Composition & Aggregation
    GeneticAlgorithm o-- Problem
    GeneticAlgorithm o-- SelectionOperator
    GeneticAlgorithm o-- CrossoverOperator
    GeneticAlgorithm o-- MutationOperator
    GeneticAlgorithm o-- ReplacementStrategy
    GeneticAlgorithm o-- StoppingCriterion
    GeneticAlgorithm o-- AdaptiveRateController
    GeneticAlgorithm o-- LocalSearchOperator
    GeneticAlgorithm ..> Population : evolves
    GeneticAlgorithm ..> OptimizationResult : returns
    Population *-- Individual
    Individual *-- Chromosome
```

---

## 3. Module & Responsibility Table

| Path | Responsibility |
| --- | --- |
| `ga_framework/core/engine.py` | Generic `GeneticAlgorithm` engine implementing the 10-step evolutionary loop (no problem-specific logic). |
| `ga_framework/core/individual.py` | Wraps a `Chromosome` with its cached `fitness` value, validation, and safe `copy()`. |
| `ga_framework/core/population.py` | Manages a collection of `Individual` objects and computes `best`, `worst`, `mean`, `median`, and `std` fitness. |
| `ga_framework/core/result.py` | `OptimizationResult` dataclass holding best solution, runtime, generations, and convergence histories (`best`, `mean`, `median`, `std`, `diversity`, `pc`, `pm`). |
| `ga_framework/core/stopping.py` | Decoupled stopping criteria (`MaxCriterion`, `TargetFitness`, `StagnationCriterion`) with `reset()` for multi-seed runs. |
| `ga_framework/core/adaptive.py` | `AdaptiveRateController` for Variant 4 (AGA), adjusting `Pc` and `Pm` based on fitness standard deviation. |
| `ga_framework/chromosomes/` | Abstract `Chromosome` + 4 validated concrete types: `BinaryChromosome`, `RealChromosome`, `IntegerChromosome`, `PermutationChromosome`. |
| `ga_framework/operators/` | Abstract interfaces and concrete implementations for Selection, Crossover, Mutation, Replacement, and Local Search (`localSearch.py`). |
| `ga_framework/problems/` | Abstract `Problem` + `RosenbrockProblem`, `FeatureSelectionProblem`, `TSPProblem`, `HyperparameterOptimizationProblem`. |
| `ga_framework/variants.py` | Factory functions configuring all 5 GA variants (`simple_ga`, `elitist_ga`, `steady_state_ga`, `adaptive_ga`, `memetic_ga`) using composition over inheritance. |
| `ga_framework/utils/statistics.py` | Multi-seed runner, summary statistics, history alignment, Wilcoxon / Mann-Whitney U tests, Markdown table & CSV export. |
| `ga_framework/utils/visualization.py` | Matplotlib plots: convergence curves (±1 std), boxplots, adaptive rates dynamics, and 2D TSP tour plot. |
| `demo.py` | Deliverable D5 live demonstration running the same `GeneticAlgorithm` class on all 4 problems. |
| `experiments/run_experiments.py` | Reproducible multi-seed experiments for Part V (8 factors) and Deliverable D3 (Application C2). |

---

## 4. Answers to Reflection Questions

### Task 1 — Architecture & OOP Design

- **Q1.1: Why should the optimization problem be completely independent of the Genetic Algorithm engine?**
  Decoupling ensures the engine only calls `problem.create_random_chromosome(rng)` and `problem.evaluate(chromosome)`. This lets one tested engine solve continuous functions, feature selection, routing, and ML hyperparameter tuning without duplicating evolutionary loop logic or introducing bugs when adding new problems.
- **Q1.2: How can abstraction be used to define common interfaces for genetic operators?**
  Using Python's `abc.ABC` and `@abstractmethod`, each role (`SelectionOperator`, `CrossoverOperator`, `MutationOperator`, `ReplacementStrategy`, `StoppingCriterion`, `LocalSearchOperator`) defines a strict method contract. Python refuses to instantiate any subclass missing the required method.
- **Q1.3: How does polymorphism allow different crossover methods to be executed by the same algorithm without type-checking?**
  The engine simply calls `self.crossover.crossover(p1.chromosome, p2.chromosome, rng)`. Whether `self.crossover` is `SBXCrossover`, `OXCrossover`, or `UniformCrossover`, the same line works with zero `if isinstance(...)` branches inside `GeneticAlgorithm`.
- **Q1.4: What are the software engineering advantages of composition over inheritance for configuring operators?**
  With inheritance, combining 4 selections × 8 crossovers × 7 mutations × 3 replacements would cause a combinatorial explosion of subclasses (672+ classes). With composition (and factory functions in `variants.py`), components are mixed and matched at runtime, unit-tested independently, and reused across variants.
- **Q1.5: How can the framework be extended with new operators or problem types without modifying core classes (Open/Closed Principle)?**
  The core engine is *closed for modification* and *open for extension*: adding a new problem (like `HyperparameterOptimizationProblem`) or a new operator (like `IntegerHillClimbingLocalSearch`) only requires creating a new subclass that implements the existing abstract contract and passing it into `GeneticAlgorithm`.

### Task 2 — Chromosome Representations

- **Q2.1: What are the advantages and limitations of each representation?**
  - **Binary:** simple, compact, ideal for subset selection; poor precision and Hamming cliffs for continuous variables.
  - **Real-Valued:** natural precision and smooth neighborhoods for continuous problems; requires specialized crossover/mutation and bound clipping.
  - **Integer:** exact discrete modeling (hyperparameters, scheduling); step-size tuning is tricky when genes have mixed scales or categorical meanings.
  - **Permutation:** enforces bijection (every city/symbol appears exactly once); standard crossover/mutation breaks validity and requires order-preserving operators.
- **Q2.2: Which representation is best suited for continuous optimization, and why?**
  `RealChromosome`, because it represents floating-point decision variables directly without discretization error, scales cleanly with dimension, and pairs with continuous operators (`SBX`, `BLX-α`, `Gaussian`, `Polynomial`) that exploit local smoothness.
- **Q2.3: Why does a conventional one-point crossover corrupt permutation chromosomes?**
  Splitting two permutations and concatenating the left half of parent 1 with the right half of parent 2 almost always creates **duplicate elements** and **missing elements**, violating the bijection constraint (e.g., visiting the same city twice and skipping another in TSP).
- **Q2.4: How can chromosome validity (bounds or permutation uniqueness) be guaranteed after crossover and mutation?**
  Two layers work together: (1) operators construct valid offspring by design (`np.clip` to `[lower, upper]` for real/integer, `OX`/`PMX` and `Swap`/`Insertion` for permutations, `0/1` flips for binary), and (2) every chromosome subclass runs `validate()` inside `__init__` and marks its NumPy gene array read-only so invalid states cannot silently enter the population.
- **Q2.5: How can a user integrate a custom chromosome representation (e.g., tree or mixed-type) into the framework?**
  Subclass `Chromosome` (implementing `copy()` and `validate()`), create a matching `Problem` subclass plus compatible `CrossoverOperator` and `MutationOperator` subclasses, and inject them into `GeneticAlgorithm` without changing the engine.

### Task 3 — Evolutionary Mechanisms & Genetic Operators

- **Q3.1: What is the mathematical principle behind each selection method?**
  - **Roulette Wheel:** probability $p_i = w_i / \sum_j w_j$ after fitness shifting (and negation for minimization).
  - **SUS:** same cumulative probability wheel, sampled with $N$ equally spaced pointers spaced by $1/N$ from a single uniform offset $u \in [0, 1/N)$ to reduce variance.
  - **Rank Selection:** sorts individuals and assigns $p_i = r_i / \sum_{k=1}^N k$ where $r_i \in \{1, \dots, N\}$, decoupling probability from raw fitness magnitude.
  - **Tournament Selection:** draws $k$ individuals uniformly without replacement and picks the best; higher $k$ raises the probability of picking top individuals exponentially.
- **Q3.2: How does selection pressure (e.g., tournament size $k$) influence population diversity and premature convergence?**
  Higher pressure (large $k$) rapidly multiplies top individuals, accelerating convergence but draining diversity and risking premature convergence to a local optimum. Lower pressure preserves diversity longer at the cost of slower convergence.
- **Q3.3: What are the structural differences between one-point and uniform crossover?**
  One-point cuts both parents at a single index and swaps contiguous tails (strong positional bias, preserves adjacent building blocks). Uniform decides independently per gene with probability 0.5 (zero positional bias, mixes non-adjacent genes freely).
- **Q3.4: Why is Simulated Binary Crossover (SBX) particularly effective for real-valued optimization?**
  SBX mimics the search distribution of single-point binary crossover directly on continuous numbers. Its spread factor $\eta_c$ smoothly controls locality: small $\eta_c$ explores far from parents, while large $\eta_c$ creates offspring concentrated near parents for fine exploitation.
- **Q3.5: How do mutation operators balance exploration versus exploitation?**
  Mutation reintroduces lost alleles and prevents stagnation. Low mutation probability or small step sizes (`Gaussian` with small $\sigma$, high $\eta_m$) perform fine local exploitation; higher rates or large steps (`Uniform`, `RandomResetting`, large $\sigma$) promote global exploration.
- **Q3.6: How does elitism influence convergence speed and the risk of getting trapped in local optima?**
  Elitism guarantees monotonic improvement of the best fitness across generations and speeds up convergence by never losing the best solution. However, an excessively high elitism rate fills the population with near-identical copies of one solution, shrinking diversity and increasing local-optimum trapping.
- **Q3.7: Can every genetic operator be applied to every chromosome representation? How should compatibility be enforced?**
  No — for example, `SBXCrossover` is meaningless on permutations and `TwoOptLocalSearch` only applies to permutations. Compatibility is enforced cleanly at the operator level via explicit `isinstance(...)` checks that raise `TypeError` immediately, keeping the engine itself generic.

### Task 4 — Genetic Algorithm Engine

- **Q4.1: How can the algorithm seamlessly support both minimization and maximization problems?**
  A single boolean flag `minimize` is passed through the engine to `Population.best/worst`, every `SelectionOperator`, `ReplacementStrategy`, `StoppingCriterion`, and `LocalSearchOperator`. Selection shifts and negates scores when `minimize=True`; comparisons flip cleanly between `<`/`min` and `>`/`max`.
- **Q4.2: How should infeasible solutions (violating domain constraints) be handled?**
  Depending on the problem, via (a) preventive encoding/repair (as done with `clip` and `OX`/`PMX`), (b) rejecting invalid chromosomes via `validate()`, or (c) penalizing infeasible solutions inside `Problem.evaluate()` (e.g., assigning `1.0 + lam` to an all-zero mask in `FeatureSelectionProblem`).
- **Q4.3: How can static or dynamic penalty functions be cleanly integrated into the framework?**
  Inside `Problem.evaluate(chromosome)` as $J(X) = f(X) + \lambda \cdot g(X)$. Static penalties add a fixed weight (like $\lambda \cdot \frac{\sum x_i}{n}$ in Feature Selection); dynamic penalties can accept the current generation count or schedule $\lambda(t)$ while keeping the engine completely unchanged.
- **Q4.4: How can the engine avoid unnecessary fitness evaluations (e.g., fitness caching or dirty flags)?**
  `Individual.fitness` stays `None` until evaluated; `Engine._evaluate()` skips individuals where `ind.fitness is not None`. When neither crossover nor mutation modifies a cloned child, the engine copies the parent's existing fitness directly. Additionally, expensive problems (`FeatureSelectionProblem`, `HyperparameterOptimizationProblem`) cache fitness values by `chromosome.genes.tobytes()`.
- **Q4.5: How can strict experimental reproducibility be guaranteed across runs using NumPy Generators?**
  Each `GeneticAlgorithm` creates a single local `rng = np.random.default_rng(self.seed)` at the start of `run()` and passes it explicitly to every stochastic component (initialization, selection, crossover, mutation, local search). No global `np.random` state is used, and stateful components (`stopping_criterion`, `rate_adapter`) call `reset()` before each run.
- **Q4.6: How can stopping criteria be implemented independently of the core engine loop?**
  Via the `StoppingCriterion` ABC exposing `should_stop(generation, population, minimize)` and `reset()`. The engine simply loops `while not self.stopping_criterion.should_stop(...)`, so swapping `MaxCriterion`, `TargetFitness`, or `StagnationCriterion` requires zero edits to the loop.
