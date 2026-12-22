from abc import ABC, abstractmethod
import numpy as np

from ga_framework.chromosomes.base import Chromosome
from ga_framework.core.individual import Individual


class SelectionOperator(ABC):

    @abstractmethod
    def select(
        self, population, num_parents, rng, minimize: bool = True
    ) -> list[Individual]:
        pass

    def _validate_inputs(self, population, num_parents) -> None:
        if len(population) == 0:
            raise ValueError("population cannot be empty")
        if num_parents <= 0:
            raise ValueError("num_parents must be positive")
        if any(not ind.is_evaluated for ind in population):
            raise ValueError("All individuals must be evaluated")

    def find_probability(self, population, minimize: bool = True) -> np.ndarray:
        scores = np.array([ind.fitness for ind in population], dtype=float)
        if minimize:
            scores = -scores
        weights = scores - scores.min()
        total = weights.sum()
        if total == 0:
            return np.full(len(population), 1.0 / len(population))
        return weights / total


class CrossoverOperator(ABC):

    @abstractmethod
    def crossover(self, parent1, parent2, rng) -> tuple[Chromosome, Chromosome]:
        pass


class MutationOperator(ABC):

    @abstractmethod
    def mutate(self, chromosome, rng, mutation_prob) -> Chromosome:
        pass


class ReplacementStrategy(ABC):

    @abstractmethod
    def replace(
        self, population, offspring, minimize: bool = True
    ) -> list[Individual]:
        pass

    def _validate_inputs(self, population, offspring) -> None:
        if len(population) == 0:
            raise ValueError("population cannot be empty")
        if any(not ind.is_evaluated for ind in population):
            raise ValueError("All individuals must be evaluated")
        if any(not ind.is_evaluated for ind in offspring):
            raise ValueError("All individuals must be evaluated")
            
