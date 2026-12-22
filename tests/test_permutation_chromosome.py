import numpy as np
import pytest

from ga_framework.chromosomes.base import Chromosome
from ga_framework.chromosomes.permutation import PermutationChromosome


def test_permutation_valid_inputs():
    for genes in ([0], [2, 0, 4, 1, 3], np.array([3, 0, 2, 1], dtype=np.int32)):
        c = PermutationChromosome(genes)
        assert isinstance(c, Chromosome)
        assert c.length == len(genes)
        assert c.genes.dtype == np.int64
        np.testing.assert_array_equal(c.genes, genes)


def test_permutation_rejects_invalid_inputs():
    bad_inputs = [
        [False, True],
        [0.0, 1.0],
        ["0", "1"],
        [-1, 0, 1],
        [1, 2, 3],
        [0, 1, 1, 2],
        [],
        [[0, 1], [1, 0]],
    ]
    for bad in bad_inputs:
        with pytest.raises(ValueError):
            PermutationChromosome(bad)


def test_permutation_immutability_and_copy():
    source = np.array([2, 0, 1], dtype=np.int32)
    c = PermutationChromosome(source)
    source[0] = 1
    np.testing.assert_array_equal(c.genes, [2, 0, 1])

    assert c.genes.flags.writeable is False
    with pytest.raises(ValueError):
        c.genes[0] = 0

    copied = c.copy()
    assert copied is not c
    assert type(copied) is PermutationChromosome
    assert copied._genes is not c._genes
    np.testing.assert_array_equal(copied.genes, [2, 0, 1])
