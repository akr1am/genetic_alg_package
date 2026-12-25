# =============================================================================
# OWNER: P1 (1/5 Python) — OOP Architecture, Chromosomes & Core Data Structures
# BRIEF LANDMARK: Sections 1-3 (Task 1 & Task 2), Deliverable D1 (UML + Q1 & Q2)
# WHAT THIS FILE DOES: Defines the abstract parent class (blueprint) that ALL
#   chromosome types must inherit from so the GA engine can treat them the same.
# =============================================================================

from abc import ABC, abstractmethod
import numpy as np


# ABC = Abstract Base Class. You cannot create a raw Chromosome() directly;
# you must create one of its child classes (Binary, Real, Integer, Permutation).
class Chromosome(ABC):
    # Child classes set this (e.g. np.int8 or np.float64) to lock the array type.
    _dtype = None

    def __init__(self, genes):
        # Convert whatever list/array was passed in into a fresh NumPy array copy.
        self._genes = np.array(genes)
        cls_name = type(self).__name__

        # Every chromosome must be a flat 1D vector with at least one gene.
        if self._genes.ndim != 1:
            raise ValueError(f"{cls_name} genes must be a 1D array")
        if len(self._genes) == 0:
            raise ValueError(f"{cls_name} genes cannot be empty")

        # Calls the child class's own validation rules (polymorphism!).
        self.validate()

        # Standardize the data type (e.g. convert Python ints to np.int64).
        if self._dtype is not None and self._genes.dtype != self._dtype:
            self._genes = self._genes.astype(self._dtype)

        # Make the gene array READ-ONLY so no other code can secretly edit it
        # and make a saved fitness score go out of sync with the genes.
        self._genes.flags.writeable = False

    # @property lets callers write chrom.genes like a normal attribute, while
    # keeping _genes read-only (no accidental chrom.genes = ... overwrites).
    @property
    def genes(self) -> np.ndarray:
        return self._genes

    @property
    def length(self) -> int:
        return len(self._genes)

    # @abstractmethod forces every child class to write its own version.
    @abstractmethod
    def copy(self) -> "Chromosome":
        """Copies the chromosome and returns a new instance of the same type."""
        pass

    @abstractmethod
    def validate(self) -> None:
        """Raises ValueError if the chromosome violates its constraints."""
        pass

