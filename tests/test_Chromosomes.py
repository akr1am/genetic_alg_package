import numpy as np
import pytest

from ga_framework.chromosomes.base import Chromosome
from ga_framework.chromosomes.binary import BinaryChromosome


class DummyChromosome(Chromosome):
    def copy(self):
        return DummyChromosome(self._genes)

    def validate(self):
        pass


def test_chromosome_abc_cannot_be_instantiated():
    with pytest.raises(TypeError):
        Chromosome([1, 0])

    class Incomplete(Chromosome):
        def copy(self):
            return self

    with pytest.raises(TypeError):
        Incomplete([1, 0])


def test_base_chromosome_stores_readonly_copy_and_validates():
    source = np.array([1, 0, 1])
    c = DummyChromosome(source)
    source[0] = 9

    assert isinstance(c.genes, np.ndarray)
    assert c.length == 3
    np.testing.assert_array_equal(c.genes, [1, 0, 1])
    assert c.genes.flags.writeable is False

    with pytest.raises(ValueError):
        c.genes[0] = 0
    with pytest.raises(AttributeError):
        c.genes = np.array([0, 0, 0])

    for bad_shape in (1, [[1, 0], [0, 1]], []):
        with pytest.raises(ValueError):
            DummyChromosome(bad_shape)


def test_base_chromosome_copy_is_independent():
    a = DummyChromosome([1, 0, 1])
    b = a.copy()
    assert b is not a
    assert b._genes is not a._genes
    assert b.genes.flags.writeable is False
    np.testing.assert_array_equal(b.genes, a.genes)


def test_binary_valid_inputs_and_dtype():
    c = BinaryChromosome([0, 1, 1, 0])
    assert isinstance(c, Chromosome)
    assert c.length == 4
    assert c.genes.dtype == np.int8
    np.testing.assert_array_equal(c.genes, [0, 1, 1, 0])

    c64 = BinaryChromosome(np.array([1, 0, 1], dtype=np.int64))
    assert c64.genes.dtype == np.int8


def test_binary_rejects_invalid_inputs():
    bad_inputs = [
        [True, False],
        [0.0, 1.0],
        ["0", "1"],
        [0, 1, 2],
        [-1, 0, 1],
        [],
        [[0, 1], [1, 0]],
    ]
    for bad in bad_inputs:
        with pytest.raises(ValueError):
            BinaryChromosome(bad)


def test_binary_immutability_and_copy():
    source = np.array([1, 0, 1], dtype=np.int64)
    c = BinaryChromosome(source)
    source[0] = 0
    np.testing.assert_array_equal(c.genes, [1, 0, 1])

    with pytest.raises(ValueError):
        c.genes[0] = 0

    copied = c.copy()
    assert copied is not c
    assert type(copied) is BinaryChromosome
    assert copied._genes is not c._genes
    assert copied.genes.flags.writeable is False
    np.testing.assert_array_equal(copied.genes, [1, 0, 1])
