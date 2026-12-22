import numpy as np
from ga_framework.chromosomes.base import Chromosome


class PermutationChromosome(Chromosome ):
    _dtype = np.int64

    def __init__(self, genes ):
        super().__init__(genes)
       

    def copy(self) -> "PermutationChromosome":
        return PermutationChromosome(self._genes)

    def validate(self) -> None:
      if not np.issubdtype(self._genes.dtype,np.integer) :
            raise ValueError("PermutationChromosome genes must have an integer dtype")
      if not np.all((self._genes >= 0) & (self._genes < self.length)) :
            raise ValueError("PermutationChromosome genes must be in the range [0, length)")
      if len(np.unique(self._genes)) != self.length :
            raise ValueError("PermutationChromosome genes must be a permutation of [0, length)")

      