import numpy as np
import pytest

from ga_framework.chromosomes.base import Chromosome
from ga_framework.chromosomes.real import RealChromosome


def test_real_valid_scalar_and_per_gene_bounds():
    c = RealChromosome([1, -2, 0], lower=-5.0, upper=5.0)
    assert isinstance(c, Chromosome)
    assert c.length == 3
    assert c.genes.dtype == np.float64
    np.testing.assert_array_equal(c.genes, [1.0, -2.0, 0.0])
    np.testing.assert_array_equal(c.lower, [-5.0, -5.0, -5.0])
    np.testing.assert_array_equal(c.upper, [5.0, 5.0, 5.0])

    per_gene = RealChromosome([0.25, 1.5], lower=[0.0, 1.5], upper=[1.0, 1.5])
    np.testing.assert_allclose(per_gene.genes, [0.25, 1.5])


def test_real_rejects_invalid_genes_and_shapes():
    bad_genes_list = [
        [True, False],
        ["1.0", "2.0"],
        [np.nan, 0.0],
        [np.inf, 0.0],
        [],
        [[0.1, 0.2], [0.3, 0.4]],
    ]
    for bad_genes in bad_genes_list:
        with pytest.raises(ValueError):
            RealChromosome(bad_genes, lower=-10.0, upper=10.0)


def test_real_rejects_invalid_and_violated_bounds():
    invalid_bounds = [
        (None, 1.0),
        (0.0, None),
        (False, 1.0),
        (np.nan, 1.0),
        (0.0, np.inf),
        ([0.0, 0.0, 0.0], [1.0, 1.0]),
        (2.0, 1.0),
    ]
    for lower, upper in invalid_bounds:
        with pytest.raises(ValueError):
            RealChromosome([0.5, 0.5], lower=lower, upper=upper)

    for genes, lower, upper in (([-1.1, 0.0], -1.0, 1.0), ([0.0, 1.1], -1.0, 1.0)):
        with pytest.raises(ValueError):
            RealChromosome(genes, lower=lower, upper=upper)


def test_real_immutability_and_copy():
    genes_src = np.array([0.5, 1.5], dtype=np.float32)
    c = RealChromosome(genes_src, lower=[0.0, 1.0], upper=[1.0, 2.0])
    genes_src[0] = 0.9
    np.testing.assert_allclose(c.genes, [0.5, 1.5])

    for view in (c.genes, c.lower, c.upper):
        assert view.flags.writeable is False
        with pytest.raises(ValueError):
            view[0] = 99.0

    copied = c.copy()
    assert copied is not c
    assert type(copied) is RealChromosome
    assert copied._genes is not c._genes
    np.testing.assert_allclose(copied.genes, c.genes)
    np.testing.assert_allclose(copied.lower, c.lower)
    np.testing.assert_allclose(copied.upper, c.upper)
