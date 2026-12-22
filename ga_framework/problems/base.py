from abc import ABC , abstractmethod
from ga_framework.chromosomes.base import Chromosome

class Problem(ABC) :

    @abstractmethod
    def create_random_chromosome(self, rng) -> Chromosome:
        pass

    @abstractmethod
    def evaluate(self, chromosome: Chromosome) -> float:
        pass
