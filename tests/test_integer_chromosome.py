import numpy as np
import pytest

from ga_framework.chromosomes.base import Chromosome
from ga_framework.chromosomes.integer import IntegerChromosome


def test_integer_valid_scalar_and_per_gene_bounds():
    c = IntegerChromosome(np.array([0, 3, 5], dtype=np.int32), lower=0, upper=10)
    assert isinstance(c, Chromosome)
    assert c.length == 3
    assert c.genes.dtype == np.int64
    np.testing.assert_array_equal(c.genes, [0, 3, 5])
    np.testing.assert_array_equal(c.lower, [0, 0, 0])
    np.testing.assert_array_equal(c.upper, [10, 10, 10])

    per_gene = IntegerChromosome([-2, 5, 10], lower=[-2, 0, 10], upper=[2, 5, 10])
    np.testing.assert_array_equal(per_gene.genes, [-2, 5, 10])
    np.testing.assert_array_equal(per_gene.lower, [-2, 0, 10])
    np.testing.assert_array_equal(per_gene.upper, [2, 5, 10])


def test_integer_rejects_invalid_genes_and_shapes():
    for bad_genes in ([True, False], [1.5, 2.0], ["1", "2"], [], [[1, 2], [3, 4]]):
        with pytest.raises(ValueError):
            IntegerChromosome(bad_genes, lower=0, upper=10)


def test_integer_rejects_invalid_and_violated_bounds():
    invalid_bounds = [
        (None, 10),
        (0, None),
        (False, 10),
        (0.5, 10),
        ([0, 0, 0], [10, 10]),
        (5, 4),
        ([0, 6], [5, 5]),
    ]
    for lower, upper in invalid_bounds:
        with pytest.raises(ValueError):
            IntegerChromosome([1, 2], lower=lower, upper=upper)

    for genes, lower, upper in (([-1, 2], 0, 5), ([1, 6], 0, 5)):
        with pytest.raises(ValueError):
            IntegerChromosome(genes, lower=lower, upper=upper)


def test_integer_immutability_and_copy():
    genes_src = np.array([1, 4, 7], dtype=np.int32)
    low_src = np.array([0, 2, 5], dtype=np.int32)
    high_src = np.array([5, 6, 10], dtype=np.int32)

    c = IntegerChromosome(genes_src, lower=low_src, upper=high_src)
    genes_src[0] = 3
    low_src[0] = 1
    high_src[0] = 9
    np.testing.assert_array_equal(c.genes, [1, 4, 7])

    for view in (c.genes, c.lower, c.upper):
        assert view.flags.writeable is False
        with pytest.raises(ValueError):
            view[0] = 99

    copied = c.copy()
    assert copied is not c
    assert type(copied) is IntegerChromosome
    assert copied._genes is not c._genes
    np.testing.assert_array_equal(copied.genes, c.genes)
    np.testing.assert_array_equal(copied.lower, c.lower)
    np.testing.assert_array_equal(copied.upper, c.upper)
