# =============================================================================
# OWNER: P1 (1/5 Python) — OOP Architecture, Chromosomes & Core Data Structures
# BRIEF LANDMARK: Task 2B — Real-Valued Chromosome Representation (p. 3, Q2.2)
# WHAT THIS FILE DOES: Stores continuous floating-point numbers where every gene
#   stays strictly inside its own [lower, upper] box bounds (used in Rosenbrock).
# =============================================================================

import numpy as np
from ga_framework.chromosomes.base import Chromosome


class RealChromosome(Chromosome):
    # Store all genes as standard 64-bit floating-point numbers.
    _dtype = np.float64

    def __init__(self, genes, lower, upper):
        # Save lower/upper bounds first because super().__init__() calls validate().
        self._lower = None if lower is None else np.array(lower)
        self._upper = None if upper is None else np.array(upper)
        super().__init__(genes)

        # If the caller passed a single number like lower=-5.0, expand it to a
        # full array [-5.0, -5.0, ...] matching the number of genes.
        if self._lower.ndim == 0:
            self._lower = np.full(self.length, self._lower.item(), dtype=np.float64)
        elif self._lower.dtype != np.float64:
            self._lower = self._lower.astype(np.float64)

        if self._upper.ndim == 0:
            self._upper = np.full(self.length, self._upper.item(), dtype=np.float64)
        elif self._upper.dtype != np.float64:
            self._upper = self._upper.astype(np.float64)

        # Lock bounds as read-only just like the genes.
        self._lower.flags.writeable = False
        self._upper.flags.writeable = False

    # @property gives read-only access via chrom.lower and chrom.upper.
    @property
    def lower(self) -> np.ndarray:
        return self._lower

    @property
    def upper(self) -> np.ndarray:
        return self._upper

    def copy(self) -> "RealChromosome":
        return RealChromosome(self._genes, self._lower, self._upper)

    def _validate_bounds(self) -> None:
        # Both lower and upper bounds must exist.
        if self._lower is None or self._upper is None:
            raise ValueError("RealChromosome lower and upper bounds must be specified")

        # Check each bound array: numeric, no NaN/inf, scalar or 1D matching length.
        for name, bound in (("lower", self._lower), ("upper", self._upper)):
            if not (
                np.issubdtype(bound.dtype, np.floating)
                or np.issubdtype(bound.dtype, np.integer)
            ):
                raise ValueError(f"RealChromosome {name} bound must be numeric")
            if not np.all(np.isfinite(bound)):
                raise ValueError(f"RealChromosome {name} bound must be finite")
            if bound.ndim not in (0, 1):
                raise ValueError(
                    f"RealChromosome {name} bound must be a scalar or 1D array"
                )
            if bound.ndim == 1 and len(bound) != self.length:
                raise ValueError(
                    f"RealChromosome {name} bound length must match genes length"
                )

        # Lower bound can never exceed upper bound.
        if np.any(self._lower > self._upper):
            raise ValueError("RealChromosome lower bound must be <= upper bound")

        # Every gene must lie inside [lower, upper].
        if not np.all((self._genes >= self._lower) & (self._genes <= self._upper)):
            raise ValueError(
                "RealChromosome genes must be within [lower, upper]"
            )

    def validate(self) -> None:
        # Genes must be real numbers (float or int) and finite (no NaN or infinity).
        if not (
            np.issubdtype(self._genes.dtype, np.floating)
            or np.issubdtype(self._genes.dtype, np.integer)
        ):
            raise ValueError("RealChromosome genes must have a float or integer dtype")
        if not np.all(np.isfinite(self._genes)):
            raise ValueError("RealChromosome genes must be finite")
        self._validate_bounds()
