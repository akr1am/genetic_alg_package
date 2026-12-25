# =============================================================================
# OWNER: P5 (5/5 Python) — Core GA Engine, 5 Variants, Experiments & Live Demo
# BRIEF LANDMARK: Part III — 5 GA Variants (p. 6-7) & Q1.4 (Composition over Inheritance)
# WHAT THIS FILE DOES: Uses the Factory + Strategy Pattern to build all 5 GA
#   variants without creating 5 unnecessary subclasses of GeneticAlgorithm.
# =============================================================================

from ga_framework.core.adaptive import AdaptiveRateController
from ga_framework.core.engine import GeneticAlgorithm
from ga_framework.operators.replacement import (
    ElitistReplacement,
    GenerationalReplacement,
    SteadyStateReplacement,
)


# Variant 1 — Simple GA (SGA): full generational replacement, no elitism.
def simple_ga(problem, selection, crossover, mutation, stopping_criterion, **kwargs) -> GeneticAlgorithm:
    return GeneticAlgorithm(
        problem=problem,
        selection=selection,
        crossover=crossover,
        mutation=mutation,
        replacement=GenerationalReplacement(),
        stopping_criterion=stopping_criterion,
        **kwargs,
    )


# Variant 2 — Elitist GA: preserves the top E% best individuals every generation.
def elitist_ga(problem, selection, crossover, mutation, stopping_criterion, elitism_rate=0.05, **kwargs) -> GeneticAlgorithm:
    return GeneticAlgorithm(
        problem=problem,
        selection=selection,
        crossover=crossover,
        mutation=mutation,
        replacement=ElitistReplacement(elitism_rate=elitism_rate),
        stopping_criterion=stopping_criterion,
        **kwargs,
    )


# Variant 3 — Steady-State GA: replaces only the k worst individuals per step.
def steady_state_ga(problem, selection, crossover, mutation, stopping_criterion, num_replace=2, **kwargs) -> GeneticAlgorithm:
    return GeneticAlgorithm(
        problem=problem,
        selection=selection,
        crossover=crossover,
        mutation=mutation,
        replacement=SteadyStateReplacement(num_replace=num_replace),
        stopping_criterion=stopping_criterion,
        **kwargs,
    )


# Variant 4 — Adaptive GA (AGA): attaches AdaptiveRateController to tune Pc/Pm dynamically.
def adaptive_ga(problem, selection, crossover, mutation, stopping_criterion, rate_adapter=None, elitism_rate=0.05, **kwargs) -> GeneticAlgorithm:
    return GeneticAlgorithm(
        problem=problem,
        selection=selection,
        crossover=crossover,
        mutation=mutation,
        replacement=ElitistReplacement(elitism_rate=elitism_rate),
        stopping_criterion=stopping_criterion,
        rate_adapter=rate_adapter or AdaptiveRateController(),
        **kwargs,
    )


# Variant 5 — Hybrid / Memetic GA: attaches a LocalSearchOperator for Lamarckian refinement.
def memetic_ga(problem, selection, crossover, mutation, stopping_criterion, local_search, elitism_rate=0.05, **kwargs) -> GeneticAlgorithm:
    return GeneticAlgorithm(
        problem=problem,
        selection=selection,
        crossover=crossover,
        mutation=mutation,
        replacement=ElitistReplacement(elitism_rate=elitism_rate),
        stopping_criterion=stopping_criterion,
        local_search=local_search,
        **kwargs,
    )