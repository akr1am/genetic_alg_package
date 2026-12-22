import numpy as np
from ga_framework.chromosomes.base import Chromosome


class BinaryChromosome(Chromosome):
    _dtype = np.int8

    def copy(self) -> "BinaryChromosome":
        return BinaryChromosome(self._genes)

    def validate(self) -> None:
        if not np.issubdtype(self._genes.dtype, np.integer):
            raise ValueError("BinaryChromosome genes must have an integer dtype")
        if not np.all((self._genes == 0) | (self._genes == 1)):
            raise ValueError("BinaryChromosome genes must contain only 0 or 1")
