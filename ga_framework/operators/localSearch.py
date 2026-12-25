# =============================================================================
# OWNER: P5 (5/5 Python) — Core GA Engine, 5 Variants, Experiments & Live Demo
# BRIEF LANDMARK: Part III — Variant 5: Hybrid / Memetic GA & Figure 5 right (p. 6-7)
# WHAT THIS FILE DOES: Applies Lamarckian local refinement to the best individual
#   after replacement: 2-Opt (TSP), Gaussian Hill Climbing (Real), and ±1 Hill
#   Climbing (Integer / Application C2).
# =============================================================================

from abc import ABC, abstractmethod
import numpy as np

from ga_framework.chromosomes.integer import IntegerChromosome
from ga_framework.chromosomes.permutation import PermutationChromosome
from ga_framework.chromosomes.real import RealChromosome
from ga_framework.core.individual import Individual
from ga_framework.problems.base import Problem


class LocalSearchOperator(ABC):
    @abstractmethod
    def refine(
        self,
        individual: Individual,
        problem: Problem,
        rng: np.random.Generator,
        minimize: bool = True,
    ) -> Individual:
        """Return a locally improved Individual (or the original if no improvement is found)."""
        pass


class TwoOptLocalSearch(LocalSearchOperator):
    """2-Opt segment reversal for PermutationChromosome (TSP)."""

    def __init__(self, max_steps: int = 20):
        if isinstance(max_steps, (bool, np.bool_)) or not isinstance(max_steps, (int, np.integer)) or max_steps < 1:
            raise ValueError("max_steps must be an integer >= 1")
        self.max_steps = int(max_steps)

    def refine(
        self,
        individual: Individual,
        problem: Problem,
        rng: np.random.Generator,
        minimize: bool = True,
    ) -> Individual:
        if not isinstance(individual.chromosome, PermutationChromosome):
            raise TypeError("TwoOptLocalSearch requires a PermutationChromosome")

        best_genes = individual.chromosome.genes.copy()
        best_fit = (
            individual.fitness
            if individual.is_evaluated
            else problem.evaluate(individual.chromosome)
        )
        n = len(best_genes)
        if n < 2:
            return Individual(PermutationChromosome(best_genes), fitness=best_fit)

        # Repeatedly pick two cut indices (i, j) and reverse the tour segment between them;
        # keep the reversed tour whenever it strictly improves fitness (Lamarckian update).
        for _ in range(self.max_steps):
            i, j = sorted(rng.choice(n, size=2, replace=False))
            candidate_genes = best_genes.copy()
            candidate_genes[i : j + 1] = candidate_genes[i : j + 1][::-1]

            candidate_chrom = PermutationChromosome(candidate_genes)
            candidate_fit = problem.evaluate(candidate_chrom)

            improved = candidate_fit < best_fit if minimize else candidate_fit > best_fit
            if improved:
                best_genes = candidate_genes
                best_fit = candidate_fit

        return Individual(PermutationChromosome(best_genes), fitness=best_fit)


class HillClimbingLocalSearch(LocalSearchOperator):
    """Stochastic hill climbing for RealChromosome (e.g., Rosenbrock)."""

    def __init__(self, step_size: float = 0.05, max_steps: int = 20):
        if isinstance(step_size, (bool, np.bool_)) or not isinstance(step_size, (int, float, np.number)) or not np.isfinite(step_size) or step_size <= 0:
            raise ValueError("step_size must be a finite number > 0")
        if isinstance(max_steps, (bool, np.bool_)) or not isinstance(max_steps, (int, np.integer)) or max_steps < 1:
            raise ValueError("max_steps must be an integer >= 1")
        self.step_size = float(step_size)
        self.max_steps = int(max_steps)

    def refine(
        self,
        individual: Individual,
        problem: Problem,
        rng: np.random.Generator,
        minimize: bool = True,
    ) -> Individual:
        if not isinstance(individual.chromosome, RealChromosome):
            raise TypeError("HillClimbingLocalSearch requires a RealChromosome")

        chrom = individual.chromosome
        best_genes = chrom.genes.copy()
        best_fit = (
            individual.fitness
            if individual.is_evaluated
            else problem.evaluate(chrom)
        )

        # Add small Gaussian noise, clip back to [lower, upper], and keep improvements only.
        for _ in range(self.max_steps):
            noise = rng.normal(0.0, self.step_size, size=best_genes.shape)
            candidate_genes = np.clip(best_genes + noise, chrom.lower, chrom.upper)

            candidate_chrom = RealChromosome(
                candidate_genes, chrom.lower, chrom.upper
            )
            candidate_fit = problem.evaluate(candidate_chrom)

            improved = candidate_fit < best_fit if minimize else candidate_fit > best_fit
            if improved:
                best_genes = candidate_genes
                best_fit = candidate_fit

        return Individual(
            RealChromosome(best_genes, chrom.lower, chrom.upper),
            fitness=best_fit,
        )


class IntegerHillClimbingLocalSearch(LocalSearchOperator):
    """Discrete neighbor hill climbing for IntegerChromosome (e.g., Hyperparameter Tuning)."""

    def __init__(self, max_steps: int = 10):
        if isinstance(max_steps, (bool, np.bool_)) or not isinstance(max_steps, (int, np.integer)) or max_steps < 1:
            raise ValueError("max_steps must be an integer >= 1")
        self.max_steps = int(max_steps)

    def refine(
        self,
        individual: Individual,
        problem: Problem,
        rng: np.random.Generator,
        minimize: bool = True,
    ) -> Individual:
        if not isinstance(individual.chromosome, IntegerChromosome):
            raise TypeError("IntegerHillClimbingLocalSearch requires an IntegerChromosome")

        chrom = individual.chromosome
        best_genes = chrom.genes.copy()
        if individual.is_evaluated:
            best_fit = individual.fitness
        else:
            best_fit = problem.evaluate(chrom)

        # Pick one random integer gene and try moving it by -1 or +1 within its bounds;
        # keep the move only if cross-validation error improves.
        for _ in range(self.max_steps):
            idx = int(rng.integers(0, chrom.length))
            step = int(rng.choice([-1, 1]))
            candidate_genes = best_genes.copy()
            new_val = int(np.clip(candidate_genes[idx] + step, chrom.lower[idx], chrom.upper[idx]))
            if new_val == candidate_genes[idx]:
                continue
            candidate_genes[idx] = new_val

            candidate_chrom = IntegerChromosome(candidate_genes, chrom.lower, chrom.upper)
            candidate_fit = problem.evaluate(candidate_chrom)

            improved = candidate_fit < best_fit if minimize else candidate_fit > best_fit
            if improved:
                best_genes = candidate_genes
                best_fit = candidate_fit

        return Individual(
            IntegerChromosome(best_genes, chrom.lower, chrom.upper),
            fitness=best_fit,
        )