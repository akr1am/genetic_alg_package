# =============================================================================
# OWNER: P1 (1/5 Python) — OOP Architecture, Chromosomes & Core Data Structures
# BRIEF LANDMARK: Task 1 — Population Management (p. 2, Figure 1)
# WHAT THIS FILE DOES: Holds a non-empty list of Individuals (one generation)
#   and provides helper methods: best, worst, mean, median, and std fitness.
# =============================================================================

import numpy as np
from ga_framework.core.individual import Individual


class Population:
    def __init__(self, individuals: list[Individual]):
        # Only accept a non-empty list containing real Individual objects.
        if not isinstance(individuals, list) or not all(isinstance(ind, Individual) for ind in individuals):
            raise TypeError('population needs to be a list of individuals')
        if len(individuals) <= 0:
            raise ValueError('population needs individuals')

        # Copy the list wrapper so external edits to the caller's list don't affect us.
        self.individuals = list(individuals)

    def _require_evaluated(self) -> None:
        # Safety check: you cannot rank or average fitness if anyone is still None.
        if any(not ind.is_evaluated for ind in self.individuals):
            raise ValueError("All individuals must be evaluated first")

    # @property lets you read pop.length; __len__ lets Python's len(pop) work.
    @property
    def length(self) -> int:
        return len(self.individuals)

    def __len__(self) -> int:
        return len(self.individuals)

    # Allows indexing like pop[0] and looping like `for ind in pop:`.
    def __getitem__(self, index):
        return self.individuals[index]

    def __iter__(self):
        return iter(self.individuals)

    def copy(self) -> "Population":
        # Deep-copies every Individual so modifying the copy won't touch the original.
        return Population([ind.copy() for ind in self.individuals])

    def best(self, minimize: bool = True) -> Individual:
        self._require_evaluated()
        # Smallest fitness wins when minimizing; largest wins when maximizing.
        if minimize:
            return min(self.individuals, key=lambda ind: ind.fitness)
        return max(self.individuals, key=lambda ind: ind.fitness)

    def worst(self, minimize: bool = True) -> Individual:
        # The worst individual is simply the best under the opposite goal.
        return self.best(not minimize)

    # Basic generation-level summary numbers recorded by the GA engine.
    def mean_fitness(self) -> float:
        self._require_evaluated()
        return float(np.mean([ind.fitness for ind in self.individuals]))

    def median_fitness(self) -> float:
        self._require_evaluated()
        return float(np.median([ind.fitness for ind in self.individuals]))

    def std_fitness(self) -> float:
        self._require_evaluated()
        return float(np.std([ind.fitness for ind in self.individuals]))
