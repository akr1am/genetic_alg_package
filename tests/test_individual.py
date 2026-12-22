import numpy as np
import pytest

from ga_framework.chromosomes.binary import BinaryChromosome
from ga_framework.chromosomes.integer import IntegerChromosome
from ga_framework.chromosomes.permutation import PermutationChromosome
from ga_framework.chromosomes.real import RealChromosome
from ga_framework.core.individual import Individual


def test_individual_wraps_all_chromosome_types():
    chromosomes = [
        BinaryChromosome([0, 1, 0]),
        RealChromosome([0.5, -1.2], lower=-5.0, upper=5.0),
        IntegerChromosome([1, 3, 2], lower=0, upper=5),
        PermutationChromosome([2, 0, 1]),
    ]
    for chrom in chromosomes:
        ind = Individual(chrom)
        assert ind.chromosome is chrom
        assert ind.fitness is None
        assert ind.is_evaluated is False


def test_individual_fitness_assignment_and_types():
    chrom = BinaryChromosome([1, 0, 1])
    for raw, expected in ((10, 10.0), (-3.5, -3.5), (np.int64(-7), -7.0)):
        ind = Individual(chrom, fitness=raw)
        assert type(ind.fitness) is float
        assert ind.fitness == expected
        assert ind.is_evaluated is True

    ind = Individual(chrom)
    ind.fitness = -12.5
    assert ind.is_evaluated is True
    ind.fitness = None
    assert ind.is_evaluated is False


def test_individual_validation():
    for bad_chrom in ([0, 1], None, "abc"):
        with pytest.raises(TypeError):
            Individual(bad_chrom)

    chrom = BinaryChromosome([1, 0])
    for bad_fitness in (True, False, 1 + 2j, "1.0", float("nan")):
        with pytest.raises(ValueError):
            Individual(chrom, fitness=bad_fitness)
        ind = Individual(chrom)
        with pytest.raises(ValueError):
            ind.fitness = bad_fitness

    ind = Individual(chrom)
    with pytest.raises(AttributeError):
        ind.chromosome = BinaryChromosome([0, 1])


def test_individual_copy_is_independent():
    evaluated = Individual(BinaryChromosome([1, 1, 0]), fitness=-4.2)
    clone = evaluated.copy()
    assert clone is not evaluated
    assert clone.chromosome is not evaluated.chromosome
    assert clone.fitness == -4.2

    clone.fitness = 9.0
    assert evaluated.fitness == -4.2
