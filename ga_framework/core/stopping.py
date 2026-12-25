# =============================================================================
# OWNER: P2 (2/5 Python) — Selection, Replacement & Stopping Criteria
# BRIEF LANDMARK: Part II — Task 4 Step 9 (p. 6) & Q4.6 (Decoupled Stopping)
# WHAT THIS FILE DOES: Defines when the GA loop stops (fixed generations,
#   target fitness reached, or stagnation with patience) without editing engine.py.
# =============================================================================

import math
from abc import ABC, abstractmethod
from ga_framework.core.population import Population


class StoppingCriterion(ABC):
    """Abstract rule checked at the end of every generation."""

    @abstractmethod
    def should_stop(self, generation: int, population: Population, minimize: bool = True) -> bool:
        """Return True if the evolutionary loop should terminate."""
        pass

    def reset(self) -> None:
        """Reset internal state between independent runs (important for multi-seed tests)."""
        pass


# 1. Fixed budget: simply stop once generation reaches max_generations.
class MaxCriterion(StoppingCriterion):
    def __init__(self, max_generations: int):
        if isinstance(max_generations, bool) or not isinstance(max_generations, int) or max_generations <= 0:
            raise ValueError("needs positive number of max generations")
        self.max_generations = max_generations

    def should_stop(self, generation: int, population: Population = None, minimize: bool = True) -> bool:
        return generation >= self.max_generations


# 2. Target fitness: stop early as soon as a "good enough" score is reached.
class TargetFitness(StoppingCriterion):
    def __init__(self, max_generations: int, target_fitness: float):
        if isinstance(max_generations, bool) or not isinstance(max_generations, int) or max_generations <= 0:
            raise ValueError("needs positive number of max generations")
        if isinstance(target_fitness, bool) or not isinstance(target_fitness, (int, float)) or not math.isfinite(target_fitness):
            raise ValueError('target should be a finite number')
        self.max_generations = max_generations
        self.target_fitness = float(target_fitness)

    def should_stop(self, generation: int, population: Population, minimize: bool = True) -> bool:
        # Always obey max_generations as a safety cap so the loop never runs forever.
        if generation >= self.max_generations:
            return True

        best = population.best(minimize).fitness
        return best <= self.target_fitness if minimize else best >= self.target_fitness


# 3. Stagnation (early stopping): stop if best fitness fails to improve by more
#    than `tol` for `patience` consecutive generations.
class StagnationCriterion(StoppingCriterion):
    def __init__(self, patience: int, max_generations: int, tol: float = 1e-9):
        if (
            isinstance(patience, bool) or not isinstance(patience, int) or patience <= 0
            or isinstance(max_generations, bool) or not isinstance(max_generations, int) or max_generations <= 0
        ):
            raise ValueError("patience and max_generations must be positive")
        if isinstance(tol, bool) or not isinstance(tol, (int, float)) or not math.isfinite(tol) or tol < 0:
            raise ValueError("tol must be a non-negative finite number")
        self.patience = patience
        self.max_generations = max_generations
        self.tol = tol
        self._best_so_far: float | None = None
        self._stagnant_generations: int = 0

    def reset(self) -> None:
        # Clears counters before a new run so reusing this object stays reproducible.
        self._best_so_far = None
        self._stagnant_generations = 0

    def should_stop(self, generation: int, population: Population, minimize: bool = True) -> bool:
        if generation >= self.max_generations:
            return True

        current_best = population.best(minimize).fitness
        # On the first check (Gen 0), record baseline best and keep going.
        if self._best_so_far is None:
            self._best_so_far = current_best
            self._stagnant_generations = 0
            return False

        # Check if the new best beat our record by more than the tolerance `tol`.
        improved = (
            current_best < self._best_so_far - self.tol
            if minimize
            else current_best > self._best_so_far + self.tol
        )

        if improved:
            self._best_so_far = current_best
            self._stagnant_generations = 0
        else:
            self._stagnant_generations += 1

        return self._stagnant_generations >= self.patience