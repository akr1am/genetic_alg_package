# =============================================================================
# OWNER: P4 (4/5 Python) — Problems, Primary Study C2, Statistics & Visualization
# BRIEF LANDMARK: Task 1 (p. 2) & Part IV (p. 7-8) — Abstract Problem Contract
# WHAT THIS FILE DOES: Defines the 2-method interface every optimization problem
#   must implement so GeneticAlgorithm never knows problem-specific details.
# =============================================================================

from abc import ABC , abstractmethod
from ga_framework.chromosomes.base import Chromosome


class Problem(ABC) :

    # Factory method: creates one valid random candidate solution for Gen 0.
    @abstractmethod
    def create_random_chromosome(self, rng) -> Chromosome:
        pass

    # Objective function: scores a candidate chromosome as a single float.
    @abstractmethod
    def evaluate(self, chromosome: Chromosome) -> float:
        pass
