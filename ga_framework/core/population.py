import numpy as np
from ga_framework.core.individual import Individual


class Population:
    def __init__(self, individuals: list[Individual]):
        if not isinstance(individuals, list) or not all(isinstance(ind, Individual) for ind in individuals):
            raise TypeError('population needs to be a list of individuals')
        if len(individuals) <= 0:
            raise ValueError('population needs individuals')

        self.individuals = list(individuals)

    def _require_evaluated(self) -> None:
        if any(not ind.is_evaluated for ind in self.individuals):
            raise ValueError("All individuals must be evaluated first")

    @property
    def length(self) -> int:
        return len(self.individuals)

    def __len__(self) -> int:
        return len(self.individuals)

    def __getitem__(self, index):
        return self.individuals[index]

    def __iter__(self):
        return iter(self.individuals)

    def copy(self) -> "Population":
        return Population([ind.copy() for ind in self.individuals])

    def best(self, minimize: bool = True) -> Individual:
        self._require_evaluated()
        if minimize:
            return min(self.individuals, key=lambda ind: ind.fitness)
        return max(self.individuals, key=lambda ind: ind.fitness)

    def worst(self, minimize: bool = True) -> Individual:
        return self.best(not minimize)

    def mean_fitness(self) -> float:
        self._require_evaluated()
        return float(np.mean([ind.fitness for ind in self.individuals]))

    def median_fitness(self) -> float:
        self._require_evaluated()
        return float(np.median([ind.fitness for ind in self.individuals]))

    def std_fitness(self) -> float:
        self._require_evaluated()
        return float(np.std([ind.fitness for ind in self.individuals]))
