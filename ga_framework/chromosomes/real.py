import numpy as np
from ga_framework.chromosomes.base import Chromosome


class RealChromosome(Chromosome):
    _dtype = np.float64

    def __init__(self, genes, lower, upper):
        self._lower = None if lower is None else np.array(lower)
        self._upper = None if upper is None else np.array(upper)
        super().__init__(genes)

        if self._lower.ndim == 0:
            self._lower = np.full(self.length, self._lower.item(), dtype=np.float64)
        elif self._lower.dtype != np.float64:
            self._lower = self._lower.astype(np.float64)

        if self._upper.ndim == 0:
            self._upper = np.full(self.length, self._upper.item(), dtype=np.float64)
        elif self._upper.dtype != np.float64:
            self._upper = self._upper.astype(np.float64)

        self._lower.flags.writeable = False
        self._upper.flags.writeable = False

    @property
    def lower(self) -> np.ndarray:
        return self._lower

    @property
    def upper(self) -> np.ndarray:
        return self._upper

    def copy(self) -> "RealChromosome":
        return RealChromosome(self._genes, self._lower, self._upper)

    def _validate_bounds(self) -> None:
        if self._lower is None or self._upper is None:
            raise ValueError("RealChromosome lower and upper bounds must be specified")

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

        if np.any(self._lower > self._upper):
            raise ValueError("RealChromosome lower bound must be <= upper bound")

        if not np.all((self._genes >= self._lower) & (self._genes <= self._upper)):
            raise ValueError(
                "RealChromosome genes must be within [lower, upper]"
            )

    def validate(self) -> None:
        if not (
            np.issubdtype(self._genes.dtype, np.floating)
            or np.issubdtype(self._genes.dtype, np.integer)
        ):
            raise ValueError("RealChromosome genes must have a float or integer dtype")
        if not np.all(np.isfinite(self._genes)):
            raise ValueError("RealChromosome genes must be finite")
        self._validate_bounds()
