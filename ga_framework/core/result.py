# =============================================================================
# OWNER: P1 (1/5 Python) — OOP Architecture, Chromosomes & Core Data Structures
# BRIEF LANDMARK: Task 4 — Step 10 of Pipeline (OptimizationResult, p. 6)
# WHAT THIS FILE DOES: Packages the final answer and full per-generation
#   history returned by GeneticAlgorithm.run() into one clean container object.
# =============================================================================

from dataclasses import dataclass , field
from ga_framework.core.individual import Individual


# @dataclass automatically writes __init__, __repr__, and equality checks for us!
@dataclass
class OptimizationResult:
    best_individual: Individual
    best_fitness: float
    generations_run: int
    elapsed_time: float

    # Per-generation convergence history (one entry per generation, starting at Gen 0).
    # field(default_factory=list) gives each result its OWN fresh empty list.
    history_best: list[float] = field(default_factory=list)
    history_mean: list[float] = field(default_factory=list)
    history_median: list[float] = field(default_factory=list)
    history_std: list[float] = field(default_factory=list)
    history_diversity: list[float] = field(default_factory=list)
    # Tracked so we can plot Adaptive GA (Variant 4) crossover/mutation rates (Figure 5).
    history_pc: list[float] = field(default_factory=list)
    history_pm: list[float] = field(default_factory=list)