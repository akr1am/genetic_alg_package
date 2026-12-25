# =============================================================================
# OWNER: P3 (2/5 Python) — Crossover & Mutation Operators
# BRIEF LANDMARK: Part I — Task 3C & Figure 4 left (p. 4-5), Q2.4, Q3.5, Q3.7
# WHAT THIS FILE DOES: Implements all 7 mutation operators that inject small
#   random changes to maintain diversity and escape local optima.
# =============================================================================

from ga_framework.chromosomes.base import Chromosome
from ga_framework.chromosomes.permutation import PermutationChromosome
from ga_framework.chromosomes.binary import BinaryChromosome
from ga_framework.chromosomes.integer import IntegerChromosome
from ga_framework.chromosomes.real import RealChromosome

from ga_framework.operators.base import MutationOperator
import numpy as np


# --- A. Binary Mutation ---
# Bit-Flip (Figure 4.1): for each bit, with probability mutation_prob, flip 0->1 or 1->0.
class BitFlipMutation(MutationOperator):

    def mutate(self, chromosome: Chromosome, rng, mutation_prob: float) -> Chromosome:
        if not isinstance(chromosome, BinaryChromosome):
            raise TypeError("chromosome must be a BinaryChromosome")
        if isinstance(mutation_prob, (bool, np.bool_)) or not 0 <= mutation_prob <= 1:
            raise ValueError("mutation probability must be between 0 and 1")

        mutated = chromosome.genes.copy()

        for i in range(chromosome.length):
            if rng.random() < mutation_prob:
                mutated[i] = 1 - mutated[i]

        return BinaryChromosome(mutated)


# --- B. Integer Mutation ---
# Random Resetting: for each gene, with probability mutation_prob, replace it
# with a fresh random integer inside that gene's own [lower[i], upper[i]] range.
class RandomResettingMutation(MutationOperator):

    def mutate(self, chromosome: Chromosome, rng, mutation_prob: float) -> Chromosome:
        if not isinstance(chromosome, IntegerChromosome):
            raise TypeError("chromosome must be an IntegerChromosome")
        if isinstance(mutation_prob, (bool, np.bool_)) or not 0 <= mutation_prob <= 1:
            raise ValueError("mutation probability must be between 0 and 1")

        mutated = chromosome.genes.copy()
        for i in range(chromosome.length):
            if rng.random() < mutation_prob:
                mutated[i] = rng.integers(chromosome.lower[i], chromosome.upper[i] + 1)

        return IntegerChromosome(mutated, chromosome.lower, chromosome.upper)


# --- C. Permutation Mutations (keep every city appearing exactly once) ---
# Swap Mutation (Figure 4.2): with probability mutation_prob, swap two random positions.
class SwapMutation(MutationOperator):

    def mutate(self, chromosome: Chromosome, rng, mutation_prob: float) -> Chromosome:
        if not isinstance(chromosome, PermutationChromosome):
            raise TypeError("chromosome must be a PermutationChromosome")
        if isinstance(mutation_prob, (bool, np.bool_)) or not 0 <= mutation_prob <= 1:
            raise ValueError("mutation probability must be between 0 and 1")

        mutated = chromosome.genes.copy()
        if len(mutated) < 2:
            return PermutationChromosome(mutated)
        if rng.random() < mutation_prob:
            i, j = rng.choice(chromosome.length, size=2, replace=False)
            mutated[i], mutated[j] = mutated[j], mutated[i]

        return PermutationChromosome(mutated)


# Insertion Mutation: remove one random city and re-insert it at another random slot.
class InsertionMutation(MutationOperator):

    def mutate(self, chromosome: Chromosome, rng, mutation_prob: float) -> Chromosome:
        if not isinstance(chromosome, PermutationChromosome):
            raise TypeError("chromosome must be a PermutationChromosome")
        if isinstance(mutation_prob, (bool, np.bool_)) or not 0 <= mutation_prob <= 1:
            raise ValueError("mutation probability must be between 0 and 1")

        mutated = chromosome.genes.copy()

        if len(mutated) < 2:
            return PermutationChromosome(mutated)

        if rng.random() < mutation_prob:
            i, j = rng.choice(len(mutated), size=2, replace=False)
            gene = mutated[i]

            mutated = np.delete(mutated, i)
            mutated = np.insert(mutated, j, gene)

        return PermutationChromosome(mutated)


# --- D. Real-Valued Mutations (always clipped back inside [lower, upper]) ---
# Gaussian Mutation (Figure 4.3): add bell-curve noise scaled by sigma * gene_range.
# Small sigma -> fine local tuning (exploit); large sigma -> bigger jumps (explore).
class GaussianMutation(MutationOperator):

    def __init__(self, sigma: float = 0.1):
        if isinstance(sigma, (bool, np.bool_)) or not isinstance(
            sigma, (int, float, np.integer, np.floating)
        ):
            raise TypeError("sigma must be a real number")
        if not np.isfinite(sigma) or sigma <= 0:
            raise ValueError("sigma must be positive and finite")

        self.std = float(sigma)

    def mutate(self, chromosome: Chromosome, rng, mutation_prob: float) -> Chromosome:
        if not isinstance(chromosome, RealChromosome):
            raise TypeError("chromosome must be a RealChromosome")
        if isinstance(mutation_prob, (bool, np.bool_)) or not 0 <= mutation_prob <= 1:
            raise ValueError("mutation probability must be between 0 and 1")

        mutated = chromosome.genes.copy()

        mask = rng.random(size=chromosome.length) < mutation_prob
        noise = rng.normal(loc=0.0, scale=self.std, size=np.sum(mask))

        mutated[mask] = np.clip(
            mutated[mask] + noise * (chromosome.upper[mask] - chromosome.lower[mask]),
            chromosome.lower[mask],
            chromosome.upper[mask],
        )

        return RealChromosome(mutated, chromosome.lower, chromosome.upper)


# Polynomial Mutation: standard bounded mutation paired with SBX.
# Distribution index eta_m controls jump size (large eta_m -> small local tweaks).
class PolynomialMutation(MutationOperator):

    def __init__(self, eta_m: float = 20.0):
        if isinstance(eta_m, (bool, np.bool_)) or not isinstance(
            eta_m, (int, float, np.integer, np.floating)
        ):
            raise TypeError("eta_m must be a real number")
        if not np.isfinite(eta_m) or eta_m <= 0:
            raise ValueError("eta_m must be positive and finite")

        self.eta_m = float(eta_m)

    def mutate(self, chromosome: Chromosome, rng, mutation_prob: float) -> Chromosome:
        if not isinstance(chromosome, RealChromosome):
            raise TypeError("chromosome must be a RealChromosome")
        if isinstance(mutation_prob, (bool, np.bool_)) or not 0 <= mutation_prob <= 1:
            raise ValueError("mutation probability must be between 0 and 1")

        mutated = chromosome.genes.copy().astype(float)

        for i in range(chromosome.length):
            low = chromosome.lower[i]
            high = chromosome.upper[i]
            span = high - low
            if span == 0:
                continue

            if rng.random() < mutation_prob:
                x = mutated[i]
                delta_1 = (x - low) / span
                delta_2 = (high - x) / span

                u = rng.random()
                mut_pow = 1.0 / (self.eta_m + 1.0)

                if u <= 0.5:
                    xy = 1.0 - delta_1
                    val = 2.0 * u + (1.0 - 2.0 * u) * (xy ** (self.eta_m + 1.0))
                    delta_q = (val ** mut_pow) - 1.0
                else:
                    xy = 1.0 - delta_2
                    val = 2.0 * (1.0 - u) + 2.0 * (u - 0.5) * (xy ** (self.eta_m + 1.0))
                    delta_q = 1.0 - (val ** mut_pow)

                mutated[i] = np.clip(x + delta_q * span, low, high)

        return RealChromosome(mutated, chromosome.lower, chromosome.upper)


# Uniform Mutation: replace a chosen gene with a totally random value in [low, high]
# (pure exploration — resets the gene anywhere inside its allowed range).
class UniformMutation(MutationOperator):

    def mutate(self, chromosome: Chromosome, rng, mutation_prob: float) -> Chromosome:
        if not isinstance(chromosome, RealChromosome):
            raise TypeError("chromosome must be a RealChromosome")
        if isinstance(mutation_prob, (bool, np.bool_)) or not 0 <= mutation_prob <= 1:
            raise ValueError("mutation probability must be between 0 and 1")

        mutated = chromosome.genes.copy()
        for i in range(chromosome.length):
            if rng.random() < mutation_prob:
                mutated[i] = rng.uniform(chromosome.lower[i], chromosome.upper[i])

        return RealChromosome(mutated, chromosome.lower, chromosome.upper)
