
# =============================================================================
# OWNER: P4 (4/5 Python) — Problems, Primary Study C2, Statistics & Visualization
# BRIEF LANDMARK: Part IV — Domain D, Application D1 (Rosenbrock, p. 8)
# WHAT THIS FILE DOES: Defines the classic non-convex Rosenbrock benchmark
#   f(x) = sum(100*(x_{i+1} - x_i^2)^2 + (1 - x_i)^2), global min = 0 at [1,...,1].
# =============================================================================

from ga_framework.problems.base import Problem
from ga_framework.chromosomes.real import RealChromosome
import numpy as np

class RosenbrockProblem(Problem) :

    def __init__(self ,dim:int = 2 , upper :float = 5.0 , lower:float = -5.0 ):
        if (
            isinstance(lower, bool)
            or isinstance(upper, bool)
            or not isinstance(lower, (int, float))
            or not isinstance(upper, (int, float))
            or not np.isfinite(lower)
            or not np.isfinite(upper)
        ):
            raise ValueError('lower and upper bounds should be numbers')
        if isinstance(dim, bool) or not isinstance(dim, int) or dim < 2:
            raise ValueError('dimention should be 2 or more ')
        if lower >= upper :
            raise ValueError("lower bound should be less than upper bound ")

        self.dim = dim 
        self.upper = upper
        self.lower = lower 

    def create_random_chromosome(self,rng) ->RealChromosome:
        # Sample dim random floats uniformly inside [lower, upper].
        genes = rng.uniform(self.lower , self.upper , size=self.dim)
        return RealChromosome(genes,self.lower,self.upper)

    def evaluate(self, chromosome: RealChromosome) -> float:

        if not isinstance(chromosome, RealChromosome):
            raise TypeError("RosenbrockProblem expects a RealChromosome")
        
        if chromosome.length != self.dim:
            raise ValueError(f"Expected chromosome of length {self.dim}, got {chromosome.length}")

        # Vectorized Rosenbrock formula (no Python loop needed — fast NumPy array math).
        x = chromosome.genes
        return float(np.sum(100.0 * (x[1:] - x[:-1] ** 2) ** 2 + (1.0 - x[:-1]) ** 2))


# Backwards-compatible alias for the earlier class name.
Rosenbrock = RosenbrockProblem
    
