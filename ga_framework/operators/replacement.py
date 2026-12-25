# =============================================================================
# OWNER: P2 (2/5 Python) — Selection, Replacement & Stopping Criteria
# BRIEF LANDMARK: Part I — Task 3D & Figure 4 right (p. 5), Q3.6
# WHAT THIS FILE DOES: Implements the 3 replacement strategies that form the
#   next generation (Generational, Elitist, and Steady-State).
# =============================================================================

import numpy as np

from ga_framework.core.individual import Individual
from ga_framework.operators.base import ReplacementStrategy


# 1. Generational Replacement (used by Variant 1: Simple GA):
#    Every parent is replaced by the new offspring. High exploration, but can
#    accidentally lose the best solution found so far.
class GenerationalReplacement(ReplacementStrategy):

    def replace(
        self, population, offspring, minimize: bool = True
    ) -> list[Individual]:
        self._validate_inputs(population, offspring)
        if len(offspring) < len(population):
            raise ValueError("offspring length cannot be less than population length")
        return [ind.copy() for ind in offspring[: len(population)]]


# 2. Elitist Replacement (used by Variant 2: Elitist GA):
#    Copies the top E% best parents unchanged, then fills the remaining slots
#    with the best offspring. Guarantees the best fitness never gets worse!
class ElitistReplacement(ReplacementStrategy):

    def __init__(self, elitism_rate: float = 0.05):
        if isinstance(elitism_rate, (bool, np.bool_)) or not isinstance(
            elitism_rate, (int, float, np.integer, np.floating)
        ):
            raise ValueError("elitism_rate should be a number")
        if not 0.0 <= elitism_rate < 1.0:
            raise ValueError(
                f"elitism_rate must be in [0.0, 1.0), got {elitism_rate}"
            )
        self.elitism_rate = float(elitism_rate)

    def replace(
        self, population, offspring, minimize: bool = True
    ) -> list[Individual]:
        self._validate_inputs(population, offspring)
        # Keep at least 1 elite whenever elitism_rate > 0.
        n_elites = (
            max(1, int(len(population) * self.elitism_rate))
            if self.elitism_rate > 0
            else 0
        )
        needed = len(population) - n_elites
        if len(offspring) < needed:
            raise ValueError(
                "offspring does not have enough individuals to fill non-elite slots"
            )

        # Sort both lists best-first (ascending for minimize, descending for maximize).
        sorted_pop = sorted(
            population, key=lambda ind: ind.fitness, reverse=not minimize
        )
        sorted_offspring = sorted(
            offspring, key=lambda ind: ind.fitness, reverse=not minimize
        )
        next_gen = sorted_pop[:n_elites] + sorted_offspring[:needed]
        return [ind.copy() for ind in next_gen]


# 3. Steady-State Replacement (used by Variant 3: Steady-State GA):
#    Incremental update — drops only the k worst parents and inserts the k best
#    offspring. Much faster per generation because fewer children are evaluated.
class SteadyStateReplacement(ReplacementStrategy):

    def __init__(self, num_replace: int = 2):
        if isinstance(num_replace, (bool, np.bool_)) or not isinstance(
            num_replace, (int, np.integer)
        ):
            raise ValueError("num_replace should be an integer")
        if num_replace <= 0:
            raise ValueError("num_replace must be a positive integer")
        self.num_replace = int(num_replace)

    def replace(
        self, population, offspring, minimize: bool = True
    ) -> list[Individual]:
        self._validate_inputs(population, offspring)
        if len(offspring) == 0:
            raise ValueError("offspring cannot be empty")

        k = min(self.num_replace, len(population), len(offspring))
        sorted_pop = sorted(
            population, key=lambda ind: ind.fitness, reverse=not minimize
        )
        sorted_offspring = sorted(
            offspring, key=lambda ind: ind.fitness, reverse=not minimize
        )
        # Keep the (N - k) best parents + the k best new offspring.
        next_gen = sorted_pop[: len(population) - k] + sorted_offspring[:k]
        return [ind.copy() for ind in next_gen]
