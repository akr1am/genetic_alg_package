# =============================================================================
# OWNER: P1 (1/5 Python) — OOP Architecture, Chromosomes & Core Data Structures
# BRIEF LANDMARK: Task 2A — Binary Chromosome Representation (Table on p. 3)
# WHAT THIS FILE DOES: Stores a 1D array of strictly 0s and 1s (used for
#   on/off decisions like Feature Selection in Application C1).
# =============================================================================

import numpy as np
from ga_framework.chromosomes.base import Chromosome


# Inherits from Chromosome, so it automatically gets .genes, .length, and read-only safety.
class BinaryChromosome(Chromosome):
    # np.int8 uses only 1 byte per bit instead of 8 bytes (memory efficient).
    _dtype = np.int8

    def copy(self) -> "BinaryChromosome":
        # Returns a brand-new BinaryChromosome with the same genes (no shared state).
        return BinaryChromosome(self._genes)

    def validate(self) -> None:
        # Reject floats/strings like [0.5, 1.0] — only integer dtypes allowed.
        if not np.issubdtype(self._genes.dtype, np.integer):
            raise ValueError("BinaryChromosome genes must have an integer dtype")
        # Every single gene must be strictly 0 or 1.
        if not np.all((self._genes == 0) | (self._genes == 1)):
            raise ValueError("BinaryChromosome genes must contain only 0 or 1")
