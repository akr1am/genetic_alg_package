# =============================================================================
# OWNER: P1 (1/5 Python) — OOP Architecture, Chromosomes & Core Data Structures
# BRIEF LANDMARK: Task 2C — Integer Chromosome Representation (p. 3)
# WHAT THIS FILE DOES: Stores whole-number genes within per-gene [lower, upper]
#   discrete bounds (used in our main ML study: Hyperparameter Optimization C2).
# =============================================================================

import numpy as np
from ga_framework.chromosomes.base import Chromosome


class IntegerChromosome(Chromosome):
    _dtype = np.int64

    def __init__(self, genes, lower, upper):
        # Store bounds BEFORE calling super().__init__() because it runs validate().
        self._lower = None if lower is None else np.array(lower)
        self._upper = None if upper is None else np.array(upper)
        super().__init__(genes)

        # Turn single-number bounds (scalar) into arrays matching gene length.
        if self._lower.ndim == 0:
            self._lower = np.full(self.length, self._lower.item(), dtype=np.int64)
        elif self._lower.dtype != np.int64:
            self._lower = self._lower.astype(np.int64)

        if self._upper.ndim == 0:
            self._upper = np.full(self.length, self._upper.item(), dtype=np.int64)
        elif self._upper.dtype != np.int64:
            self._upper = self._upper.astype(np.int64)

        # Make bounds read-only so they cannot be accidentally modified.
        self._lower.flags.writeable = False
        self._upper.flags.writeable = False

    # @property provides read-only access to chrom.lower and chrom.upper.
    @property
    def lower(self) -> np.ndarray:
        return self._lower

    @property
    def upper(self) -> np.ndarray:
        return self._upper

    def copy(self) -> "IntegerChromosome":
        return IntegerChromosome(self._genes, self._lower, self._upper)

    def _validate_bounds(self) -> None:
        if self._lower is None or self._upper is None:
            raise ValueError(
                "IntegerChromosome lower and upper bounds must be specified"
            )

        # Both lower and upper bounds must be integers and match gene length.
        for name, bound in (("lower", self._lower), ("upper", self._upper)):
            if not np.issubdtype(bound.dtype, np.integer):
                raise ValueError(
                    f"IntegerChromosome {name} bound must have an integer dtype"
                )
            if bound.ndim not in (0, 1):
                raise ValueError(
                    f"IntegerChromosome {name} bound must be a scalar or 1D array"
                )
            if bound.ndim == 1 and len(bound) != self.length:
                raise ValueError(
                    f"IntegerChromosome {name} bound length must match genes length"
                )

        if np.any(self._lower > self._upper):
            raise ValueError("IntegerChromosome lower bound must be <= upper bound")

        # Every gene must stay inside its allowed [lower, upper] range.
        if not np.all((self._genes >= self._lower) & (self._genes <= self._upper)):
            raise ValueError(
                "IntegerChromosome genes must be within [lower, upper]"
            )

    def validate(self) -> None:
        # Reject floats — only integer arrays are allowed.
        if not np.issubdtype(self._genes.dtype, np.integer):
            raise ValueError("IntegerChromosome genes must have an integer dtype")
        self._validate_bounds()
