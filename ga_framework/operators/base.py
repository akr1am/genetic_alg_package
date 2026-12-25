# =============================================================================
# OWNER: P2 (2/5 Python) — Selection, Replacement & Stopping Criteria
# BRIEF LANDMARK: Task 1 & Task 3 (p. 2-5), Q1.2, Q1.3, Q3.1, Q4.1
# WHAT THIS FILE DOES: Defines the 4 abstract operator contracts (Selection,
#   Crossover, Mutation, Replacement) plus shared helper methods for selection
#   probabilities and input checks.
# =============================================================================

from abc import ABC, abstractmethod
import numpy as np

from ga_framework.chromosomes.base import Chromosome
from ga_framework.core.individual import Individual


class SelectionOperator(ABC):
    """Blueprint for any operator that chooses parent individuals for reproduction."""

    @abstractmethod
    def select(
        self, population, num_parents, rng, minimize: bool = True
    ) -> list[Individual]:
        pass

    def _validate_inputs(self, population, num_parents) -> None:
        # Make sure the population is non-empty, we ask for >= 1 parent,
        # and every individual already has a computed fitness score.
        if len(population) == 0:
            raise ValueError("population cannot be empty")
        if num_parents <= 0:
            raise ValueError("num_parents must be positive")
        if any(not ind.is_evaluated for ind in population):
            raise ValueError("All individuals must be evaluated")

    def find_probability(self, population, minimize: bool = True) -> np.ndarray:
        """Convert raw fitness scores into selection probabilities summing to 1."""
        scores = np.array([ind.fitness for ind in population], dtype=float)
        # When minimizing (smaller fitness = better), negate scores so better
        # solutions get LARGER weights.
        if minimize:
            scores = -scores
        # Shift so the worst individual has weight 0 (avoids negative probabilities).
        weights = scores - scores.min()
        total = weights.sum()
        # Edge case: if every individual has the exact same fitness, pick uniformly.
        if total == 0:
            return np.full(len(population), 1.0 / len(population))
        return weights / total


class CrossoverOperator(ABC):
    """Blueprint for combining two parent chromosomes into two children."""

    @abstractmethod
    def crossover(self, parent1, parent2, rng) -> tuple[Chromosome, Chromosome]:
        pass


class MutationOperator(ABC):
    """Blueprint for randomly modifying one chromosome with probability Pm."""

    @abstractmethod
    def mutate(self, chromosome, rng, mutation_prob) -> Chromosome:
        pass


class ReplacementStrategy(ABC):
    """Blueprint for building the next generation from old parents + new offspring."""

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
            
