# =============================================================================
# OWNER: P3 (2/5 Python) — Crossover & Mutation Operators
# BRIEF LANDMARK: Part I — Task 3B & Figure 3 (p. 4-5), Q2.3, Q2.4, Q3.3, Q3.4, Q3.7
# WHAT THIS FILE DOES: Implements all 8 crossover operators (recombination)
#   grouped by chromosome type: Binary/Integer, Real-Valued, and Permutation.
# =============================================================================

import numpy as np

from ga_framework.chromosomes.binary import BinaryChromosome
from ga_framework.chromosomes.integer import IntegerChromosome
from ga_framework.chromosomes.permutation import PermutationChromosome
from ga_framework.chromosomes.real import RealChromosome
from ga_framework.operators.base import CrossoverOperator


# --- Shared validation helpers (enforce operator/chromosome compatibility, Q3.7) ---

# Checks that both parents are Binary or Integer, same class, same length & bounds.
def _validate_position_parents(parent1, parent2):
    if not (
        isinstance(parent1, (BinaryChromosome, IntegerChromosome))
        and isinstance(parent2, (BinaryChromosome, IntegerChromosome))
    ):
        raise TypeError(
            "parents must be BinaryChromosome or IntegerChromosome instances"
        )
    if type(parent1) is not type(parent2):
        raise TypeError("the parents must be of the same Chromosome type")
    if parent1.length != parent2.length:
        raise ValueError("the parents must be of same length")
    if isinstance(parent1, IntegerChromosome):
        if not np.array_equal(parent1.lower, parent2.lower):
            raise ValueError("integer chromosomes must have the same lower bounds")
        if not np.array_equal(parent1.upper, parent2.upper):
            raise ValueError("integer chromosomes must have the same upper bounds")


# Checks that both parents are RealChromosome with matching length & bounds.
def _validate_real_parents(parent1, parent2):
    if not (
        isinstance(parent1, RealChromosome)
        and isinstance(parent2, RealChromosome)
    ):
        raise TypeError("parents must be RealChromosome instances")
    if type(parent1) is not type(parent2):
        raise TypeError("the parents must be of the same Chromosome type")
    if parent1.length != parent2.length:
        raise ValueError("the parents must be of same length")
    if not np.array_equal(parent1.lower, parent2.lower):
        raise ValueError("real chromosomes must have the same lower bounds")
    if not np.array_equal(parent1.upper, parent2.upper):
        raise ValueError("real chromosomes must have the same upper bounds")


# Checks that both parents are PermutationChromosome of the same length.
def _validate_permutation_parents(parent1, parent2):
    if not (
        isinstance(parent1, PermutationChromosome)
        and isinstance(parent2, PermutationChromosome)
    ):
        raise TypeError("parents must be PermutationChromosome instances")
    if type(parent1) is not type(parent2):
        raise TypeError("the parents must be of the same Chromosome type")
    if parent1.length != parent2.length:
        raise ValueError("the parents must be of same length")


# Wraps raw child gene arrays back into the matching Binary or Integer class.
def _build_position_children(parent1, parent2, child1_genes, child2_genes):
    if isinstance(parent1, BinaryChromosome):
        return BinaryChromosome(child1_genes), BinaryChromosome(child2_genes)
    return (
        IntegerChromosome(child1_genes, parent1.lower, parent1.upper),
        IntegerChromosome(child2_genes, parent1.lower, parent1.upper),
    )


# Validates operator hyperparameters such as alpha (BLX) and eta_c (SBX).
def _validate_real_parameter(name, value, lower=None, upper=None):
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise TypeError(f"{name} must be a real number")
    if not np.isfinite(value):
        raise ValueError(f"{name} must be finite")
    if lower is not None and value < lower:
        raise ValueError(f"{name} must be at least {lower}")
    if upper is not None and value > upper:
        raise ValueError(f"{name} must be at most {upper}")


# --- A. Binary & Integer Crossovers ---

# One-Point Crossover (Figure 3A):
# Pick 1 random cut index and swap the right halves (tails) of both parents.
# WARNING (Q2.3): Never use this on permutations — it creates duplicate cities!
class OnePointCrossover(CrossoverOperator):
    def crossover(self, parent1, parent2, rng):
        _validate_position_parents(parent1, parent2)
        if parent1.length < 2:
            return parent1.copy(), parent2.copy()

        split_point = int(rng.integers(1, parent1.length))
        child1_genes = np.concatenate(
            (parent1.genes[:split_point], parent2.genes[split_point:])
        )
        child2_genes = np.concatenate(
            (parent2.genes[:split_point], parent1.genes[split_point:])
        )
        return _build_position_children(
            parent1, parent2, child1_genes, child2_genes
        )


# Two-Point Crossover:
# Pick 2 cut indices and swap only the middle segment between the parents.
class TwoPointCrossover(CrossoverOperator):
    def crossover(self, parent1, parent2, rng):
        _validate_position_parents(parent1, parent2)
        if parent1.length < 3:
            return parent1.copy(), parent2.copy()

        cuts = np.sort(rng.choice(
            np.arange(1, parent1.length), size=2, replace=False
        ))
        split1 = int(cuts[0])
        split2 = int(cuts[1])
        if split1 == split2:
            return parent1.copy(), parent2.copy()

        child1_genes = np.concatenate(
            (
                parent1.genes[:split1],
                parent2.genes[split1:split2],
                parent1.genes[split2:],
            )
        )
        child2_genes = np.concatenate(
            (
                parent2.genes[:split1],
                parent1.genes[split1:split2],
                parent2.genes[split2:],
            )
        )
        return _build_position_children(
            parent1, parent2, child1_genes, child2_genes
        )


# Uniform Crossover (Q3.3):
# Flip a fair coin (50/50) for EVERY gene independently to decide which parent
# donates it. Zero positional bias — great for independent hyperparameters (C2).
class UniformCrossover(CrossoverOperator):
    def crossover(self, parent1, parent2, rng):
        _validate_position_parents(parent1, parent2)
        if parent1.length < 1:
            return parent1.copy(), parent2.copy()

        mask = rng.random(size=parent1.length) < 0.5
        child1_genes = parent1.genes.copy()
        child1_genes[mask] = parent2.genes[mask]
        child2_genes = parent2.genes.copy()
        child2_genes[mask] = parent1.genes[mask]

        return _build_position_children(
            parent1, parent2, child1_genes, child2_genes
        )


# --- B. Real-Valued Crossovers (continuous numbers, clipped to [lower, upper]) ---

# Arithmetic Crossover:
# Weighted average of the two parents: alpha*p1 + (1-alpha)*p2.
# Always produces children strictly between the two parents (interpolation).
class ArithmeticCrossover(CrossoverOperator):
    def crossover(self, parent1, parent2, rng):
        _validate_real_parents(parent1, parent2)

        alpha = float(rng.random())
        child1_genes = alpha * parent1.genes + (1.0 - alpha) * parent2.genes
        child2_genes = (1.0 - alpha) * parent1.genes + alpha * parent2.genes
        child1_genes = np.clip(child1_genes, parent1.lower, parent1.upper)
        child2_genes = np.clip(child2_genes, parent1.lower, parent1.upper)

        return (
            RealChromosome(child1_genes, parent1.lower, parent1.upper),
            RealChromosome(child2_genes, parent1.lower, parent1.upper),
        )


# BLX-alpha (Blend Crossover, Figure 3B):
# Picks each gene uniformly from an interval extended by `alpha * span` past
# both parents, letting children explore slightly outside the parent box.
class BLXAlphaCrossover(CrossoverOperator):
    def __init__(self, alpha=0.5):
        _validate_real_parameter("alpha", alpha, lower=0.0, upper=1.0)
        self.alpha = float(alpha)

    def crossover(self, parent1,parent2, rng):
        _validate_real_parents(parent1, parent2)

        child1_genes = np.empty(parent1.length, dtype=float)
        child2_genes = np.empty(parent2.length, dtype=float)
        for i in range(parent1.length):
            low = min(parent1.genes[i], parent2.genes[i])
            high = max(parent1.genes[i], parent2.genes[i])
            span = high - low
            lower = low - self.alpha * span
            upper = high + self.alpha * span
            child1_genes[i] = rng.uniform(lower, upper)
            child2_genes[i] = rng.uniform(lower, upper)

        child1_genes = np.clip(child1_genes, parent1.lower, parent1.upper)
        child2_genes = np.clip(child2_genes, parent1.lower, parent1.upper)
        return (
            RealChromosome(child1_genes, parent1.lower, parent1.upper),
            RealChromosome(child2_genes, parent1.lower, parent1.upper),
        )


# Simulated Binary Crossover — SBX (Figure 3B, Q3.4):
# Mimics single-point binary crossover directly on continuous numbers.
# Large eta_c keeps children close to parents (exploit); small eta_c spreads them out (explore).
class SBXCrossover(CrossoverOperator):
    def __init__(self, eta_c=20.0):
        _validate_real_parameter("eta_c", eta_c, lower=0.0)
        if float(eta_c) <= 0:
            raise ValueError("eta_c must be positive")
        self.eta_c = float(eta_c)

    def crossover(self, parent1, parent2, rng):
        _validate_real_parents(parent1, parent2)

        u = rng.random(size=parent1.length)
        beta = np.empty_like(u)
        mask = u <= 0.5
        beta[mask] = (2.0 * u[mask]) ** (1.0 / (self.eta_c + 1.0))
        beta[~mask] = (1.0 / (2.0 * (1.0 - u[~mask]))) ** (
            1.0 / (self.eta_c + 1.0)
        )

        child1_genes = 0.5 * (
            (1.0 + beta) * parent1.genes + (1.0 - beta) * parent2.genes
        )
        child2_genes = 0.5 * (
            (1.0 - beta) * parent1.genes + (1.0 + beta) * parent2.genes
        )
        child1_genes = np.clip(child1_genes, parent1.lower, parent1.upper)
        child2_genes = np.clip(child2_genes, parent1.lower, parent1.upper)

        return (
            RealChromosome(child1_genes, parent1.lower, parent1.upper),
            RealChromosome(child2_genes, parent1.lower, parent1.upper),
        )


# --- C. Permutation Crossovers (guarantee every city appears EXACTLY ONCE) ---

# Order Crossover — OX (Figure 3C):
# 1. Copy a random slice [start:end] directly from parent 1 into child 1.
# 2. Scan parent 2 circularly starting after `end`.
# 3. Fill the remaining empty slots in order, skipping cities already copied.
class OXCrossover(CrossoverOperator):
    def crossover(self, parent1, parent2, rng):
        _validate_permutation_parents(parent1, parent2)
        if parent1.length < 2:
            return parent1.copy(), parent2.copy()

        cuts = np.sort(rng.choice(parent1.length +1, size=2, replace=False))
        start = int(cuts[0])
        end = int(cuts[1])
        if start == end:
            return parent1.copy(), parent2.copy()

        def build(first, second):
            child = np.full(first.length, -1, dtype=np.int64)
            child[start:end] = first.genes[start:end]
            used = set(int(value) for value in child[start:end])
            positions = [
                (end + i) % first.length
                for i in range(first.length)
                if not (start <= (end + i) % first.length < end)
            ]
            position_index = 0
            source = np.concatenate(
                (second.genes[end:], second.genes[:end])
            )
            for value in source:
                if int(value) not in used:
                    position = positions[position_index]
                    position_index += 1
                    child[position] = value
                    used.add(int(value))
            return PermutationChromosome(child)

        return build(parent1, parent2), build(parent2, parent1)


# Partially Mapped Crossover — PMX:
# 1. Copy slice [start:end] directly from parent 1 into child 1.
# 2. For every slot outside the slice, take parent 2's city; if it is already
#    inside the copied slice, follow the mapping chain until finding a free city.
class PMXCrossover(CrossoverOperator):
    def crossover(self, parent1, parent2, rng):
        _validate_permutation_parents(parent1, parent2)
        if parent1.length < 2:
            return parent1.copy(), parent2.copy()

        cuts = np.sort(rng.choice(parent1.length +1, size=2, replace=False))
        start = int(cuts[0])
        end = int(cuts[1])
        if start == end:
            return parent1.copy(), parent2.copy()

        def build(first, second):
            child = np.full(first.length, -1, dtype=np.int64)
            child[start:end] = first.genes[start:end]
            for i in list(range(0, start)) + list(range(end, first.length)):
                value = int(second.genes[i])
                while value in set(int(x) for x in first.genes[start:end]):
                    index = int(np.where(first.genes[start:end] == value)[0][0])
                    value = int(second.genes[start + index])
                child[i] = value
            return PermutationChromosome(child)

        return build(parent1, parent2), build(parent2, parent1)


# Descriptive aliases matching the names used in the project brief.
OrderCrossover = OXCrossover
PartiallyMappedCrossover = PMXCrossover
SimulatedBinaryCrossover = SBXCrossover
BlendCrossover = BLXAlphaCrossover
