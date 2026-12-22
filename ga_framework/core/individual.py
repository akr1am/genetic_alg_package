import numpy as np
from ga_framework.chromosomes.base import Chromosome


class Individual:
    def __init__(self, chromosome: Chromosome, fitness: float | None = None):
        if not isinstance(chromosome, Chromosome):
            raise TypeError("chromosome must be an instance of Chromosome.")
        self._chromosome = chromosome
        self.fitness = fitness

    @property
    def chromosome(self) -> Chromosome:
        return self._chromosome

    @property
    def fitness(self) -> float | None:
        return self._fitness

    @fitness.setter
    def fitness(self, value: float | None) -> None:
        if value is None:
            self._fitness = None
            return
        if isinstance(
            value, (bool, np.bool_, complex, np.complexfloating)
        ) or not isinstance(value, (int, float, np.number)):
            raise ValueError("Fitness must be a real numeric value or None.")
        if np.isnan(value):
            raise ValueError("Fitness cannot be NaN.")
        self._fitness = float(value)

    @property
    def is_evaluated(self) -> bool:
        return self.fitness is not None

    def copy(self) -> "Individual":
        return Individual(self._chromosome.copy(), self.fitness)

