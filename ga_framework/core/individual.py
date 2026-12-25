# =============================================================================
# OWNER: P1 (1/5 Python) — OOP Architecture, Chromosomes & Core Data Structures
# BRIEF LANDMARK: Task 1 — Individual Management (p. 2) & Q4.4 (Fitness Caching)
# WHAT THIS FILE DOES: Pairs one Chromosome (the candidate solution) with its
#   evaluated fitness score (None means "not evaluated yet").
# =============================================================================

import numpy as np
from ga_framework.chromosomes.base import Chromosome


class Individual:
    def __init__(self, chromosome: Chromosome, fitness: float | None = None):
        # Composition: an Individual "has a" Chromosome (it does not inherit from it).
        if not isinstance(chromosome, Chromosome):
            raise TypeError("chromosome must be an instance of Chromosome.")
        self._chromosome = chromosome
        # Calls the @fitness.setter below so the initial score is also validated.
        self.fitness = fitness

    # @property gives read-only access to ind.chromosome.
    @property
    def chromosome(self) -> Chromosome:
        return self._chromosome

    @property
    def fitness(self) -> float | None:
        return self._fitness

    # Setter validates fitness whenever someone writes ind.fitness = value.
    @fitness.setter
    def fitness(self, value: float | None) -> None:
        # None is allowed and means "dirty / needs to be evaluated".
        if value is None:
            self._fitness = None
            return
        # Reject booleans, complex numbers, strings, etc.
        if isinstance(
            value, (bool, np.bool_, complex, np.complexfloating)
        ) or not isinstance(value, (int, float, np.number)):
            raise ValueError("Fitness must be a real numeric value or None.")
        # NaN breaks comparisons (min/max/sorting), so reject it early.
        if np.isnan(value):
            raise ValueError("Fitness cannot be NaN.")
        self._fitness = float(value)

    @property
    def is_evaluated(self) -> bool:
        # True once a fitness number has been assigned; helps skip redundant work.
        return self.fitness is not None

    def copy(self) -> "Individual":
        # Returns an independent copy of both the chromosome and its fitness.
        return Individual(self._chromosome.copy(), self.fitness)

