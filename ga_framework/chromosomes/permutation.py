# =============================================================================
# OWNER: P1 (1/5 Python) — OOP Architecture, Chromosomes & Core Data Structures
# BRIEF LANDMARK: Task 2D — Permutation Chromosome Representation (p. 3, Q2.3)
# WHAT THIS FILE DOES: Stores an ordering of 0..N-1 with NO duplicates (a
#   bijection), used for Traveling Salesman Problem (TSP) city tours.
# =============================================================================

import numpy as np
from ga_framework.chromosomes.base import Chromosome


class PermutationChromosome(Chromosome ):
    _dtype = np.int64

    def __init__(self, genes ):
        super().__init__(genes)
       

    def copy(self) -> "PermutationChromosome":
        return PermutationChromosome(self._genes)

    def validate(self) -> None:
      # Rule 1: values must be integers (city IDs like 0, 1, 2, ...).
      if not np.issubdtype(self._genes.dtype,np.integer) :
            raise ValueError("PermutationChromosome genes must have an integer dtype")
      # Rule 2: every city ID must be inside [0, length - 1].
      if not np.all((self._genes >= 0) & (self._genes < self.length)) :
            raise ValueError("PermutationChromosome genes must be in the range [0, length)")
      # Rule 3: NO duplicates — each city must be visited exactly once.
      if len(np.unique(self._genes)) != self.length :
            raise ValueError("PermutationChromosome genes must be a permutation of [0, length)")

      