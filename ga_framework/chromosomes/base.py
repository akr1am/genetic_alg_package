from abc import ABC, abstractmethod
import numpy as np


class Chromosome(ABC):
    _dtype = None

    def __init__(self, genes):
        self._genes = np.array(genes)
        cls_name = type(self).__name__
        if self._genes.ndim != 1:
            raise ValueError(f"{cls_name} genes must be a 1D array")
        if len(self._genes) == 0:
            raise ValueError(f"{cls_name} genes cannot be empty")

        self.validate()

        if self._dtype is not None and self._genes.dtype != self._dtype:
            self._genes = self._genes.astype(self._dtype)
        self._genes.flags.writeable = False

    @property
    def genes(self) -> np.ndarray:
        return self._genes

    @property
    def length(self) -> int:
        return len(self._genes)

    @abstractmethod
    def copy(self) -> "Chromosome":
        """Copies the chromosome and returns a new instance of the same type."""
        pass

    @abstractmethod
    def validate(self) -> None:
        """Raises ValueError if the chromosome violates its constraints."""
        pass

