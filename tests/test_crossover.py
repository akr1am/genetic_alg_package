import numpy as np
import pytest

from ga_framework.chromosomes.binary import BinaryChromosome
from ga_framework.chromosomes.integer import IntegerChromosome
from ga_framework.chromosomes.permutation import PermutationChromosome
from ga_framework.chromosomes.real import RealChromosome
from ga_framework.operators.crossover import (
    ArithmeticCrossover,
    BLXAlphaCrossover,
    OXCrossover,
    OnePointCrossover,
    PMXCrossover,
    SBXCrossover,
    TwoPointCrossover,
    UniformCrossover,
)


def test_position_crossovers_binary_and_integer():
    b1 = BinaryChromosome([1, 1, 1, 0, 0, 0])
    b2 = BinaryChromosome([0, 0, 0, 1, 1, 1])
    i1 = IntegerChromosome([0, 1, 2, 3, 4], 0, 5)
    i2 = IntegerChromosome([5, 4, 3, 2, 1], 0, 5)

    for op in (OnePointCrossover(), TwoPointCrossover(), UniformCrossover()):
        c1, c2 = op.crossover(b1, b2, np.random.default_rng(3))
        assert type(c1) is BinaryChromosome and type(c2) is BinaryChromosome
        assert np.array_equal(c1.genes + c2.genes, b1.genes + b2.genes)

        ic1, ic2 = op.crossover(i1, i2, np.random.default_rng(4))
        for child in (ic1, ic2):
            assert type(child) is IntegerChromosome
            assert np.array_equal(child.lower, i1.lower)
            assert np.array_equal(child.upper, i1.upper)
        assert np.array_equal(
            np.sort([ic1.genes, ic2.genes], axis=0),
            np.sort([i1.genes, i2.genes], axis=0),
        )


def test_position_crossovers_short_chromosomes_and_validation():
    rng = np.random.default_rng(0)
    p1, p2 = BinaryChromosome([1]), BinaryChromosome([0])
    for op in (OnePointCrossover(), TwoPointCrossover()):
        c1, c2 = op.crossover(p1, p2, rng)
        assert c1 is not p1 and c2 is not p2
        assert c1.genes[0] == 1 and c2.genes[0] == 0

    real = RealChromosome([0.5, 0.5], 0.0, 1.0)
    for op in (OnePointCrossover(), TwoPointCrossover(), UniformCrossover()):
        with pytest.raises(TypeError):
            op.crossover(real, real, rng)
        with pytest.raises(TypeError):
            op.crossover(BinaryChromosome([1, 0]), IntegerChromosome([1, 0], 0, 3), rng)
        with pytest.raises(ValueError):
            op.crossover(BinaryChromosome([1, 0, 1]), BinaryChromosome([1, 0]), rng)
        with pytest.raises(ValueError):
            op.crossover(IntegerChromosome([1, 2], 0, 3), IntegerChromosome([1, 2], 0, 4), rng)


def test_real_crossovers_bounds_and_properties():
    p1 = RealChromosome([0.2, 0.8, 0.4], 0.0, 1.0)
    p2 = RealChromosome([0.7, 0.1, 0.9], 0.0, 1.0)

    for op in (ArithmeticCrossover(), BLXAlphaCrossover(0.5), SBXCrossover(15.0)):
        c1, c2 = op.crossover(p1, p2, np.random.default_rng(5))
        for child in (c1, c2):
            assert type(child) is RealChromosome
            assert np.all((child.genes >= child.lower) & (child.genes <= child.upper))

    # BLX alpha=0 stays strictly between parents
    lo, hi = np.minimum(p1.genes, p2.genes), np.maximum(p1.genes, p2.genes)
    b1, b2 = BLXAlphaCrossover(alpha=0.0).crossover(p1, p2, np.random.default_rng(11))
    assert np.all((b1.genes >= lo) & (b1.genes <= hi))
    assert np.all((b2.genes >= lo) & (b2.genes <= hi))

    # Higher eta_c keeps SBX children closer to parents
    q1 = RealChromosome(np.full(200, 2.0), -100.0, 100.0)
    q2 = RealChromosome(np.full(200, 8.0), -100.0, 100.0)
    s_low, _ = SBXCrossover(eta_c=1.0).crossover(q1, q2, np.random.default_rng(3))
    s_high, _ = SBXCrossover(eta_c=50.0).crossover(q1, q2, np.random.default_rng(3))
    assert np.mean(np.abs(s_high.genes - q1.genes)) < np.mean(np.abs(s_low.genes - q1.genes))


def test_real_crossovers_validation():
    rng = np.random.default_rng(0)
    p1 = RealChromosome([0.1, 0.2], 0.0, 1.0)
    for op in (ArithmeticCrossover(), BLXAlphaCrossover(), SBXCrossover()):
        with pytest.raises(TypeError):
            op.crossover(BinaryChromosome([1, 0]), p1, rng)
        with pytest.raises(ValueError):
            op.crossover(p1, RealChromosome([0.3], 0.0, 1.0), rng)
        with pytest.raises(ValueError):
            op.crossover(p1, RealChromosome([0.3, 0.4], 0.0, 0.5), rng)

    for bad_alpha in (-0.1, 1.1, np.nan, True):
        with pytest.raises((TypeError, ValueError)):
            BLXAlphaCrossover(bad_alpha)
    for bad_eta in (0.0, -1.0, np.nan, True):
        with pytest.raises((TypeError, ValueError)):
            SBXCrossover(bad_eta)


def test_permutation_crossovers_validity_and_chaining():
    p1 = PermutationChromosome(list(range(10)))
    p2 = PermutationChromosome([3, 7, 1, 9, 0, 6, 2, 8, 4, 5])

    for op in (OXCrossover(), PMXCrossover()):
        for seed in range(15):
            c1, c2 = op.crossover(p1, p2, np.random.default_rng(seed))
            for child in (c1, c2):
                assert type(child) is PermutationChromosome
                assert np.array_equal(np.sort(child.genes), np.arange(10))

        # Length-1 edge case & invalid inputs
        s1, s2 = PermutationChromosome([0]), PermutationChromosome([0])
        sc1, sc2 = op.crossover(s1, s2, np.random.default_rng(0))
        assert sc1 is not s1 and np.array_equal(sc1.genes, [0])

        with pytest.raises(TypeError):
            op.crossover(IntegerChromosome([0, 1, 2], 0, 2), PermutationChromosome([0, 1, 2]), np.random.default_rng(0))
        with pytest.raises(ValueError):
            op.crossover(PermutationChromosome([0, 1, 2]), PermutationChromosome([0, 1]), np.random.default_rng(0))


def test_all_crossovers_deterministic_with_seed():
    cases = [
        (OnePointCrossover(), BinaryChromosome([1, 0, 1, 0, 1, 0]), BinaryChromosome([0, 1, 0, 1, 0, 1])),
        (TwoPointCrossover(), BinaryChromosome([1, 0, 1, 0, 1, 0]), BinaryChromosome([0, 1, 0, 1, 0, 1])),
        (UniformCrossover(), BinaryChromosome([1, 0, 1, 0, 1, 0]), BinaryChromosome([0, 1, 0, 1, 0, 1])),
        (ArithmeticCrossover(), RealChromosome([0.2, 0.8, 0.4], 0.0, 1.0), RealChromosome([0.7, 0.1, 0.9], 0.0, 1.0)),
        (BLXAlphaCrossover(0.5), RealChromosome([0.2, 0.8, 0.4], 0.0, 1.0), RealChromosome([0.7, 0.1, 0.9], 0.0, 1.0)),
        (SBXCrossover(15.0), RealChromosome([0.2, 0.8, 0.4], 0.0, 1.0), RealChromosome([0.7, 0.1, 0.9], 0.0, 1.0)),
        (OXCrossover(), PermutationChromosome([0, 1, 2, 3, 4, 5]), PermutationChromosome([5, 4, 3, 2, 1, 0])),
        (PMXCrossover(), PermutationChromosome([0, 1, 2, 3, 4, 5]), PermutationChromosome([5, 4, 3, 2, 1, 0])),
    ]
    for op, p1, p2 in cases:
        a = op.crossover(p1, p2, np.random.default_rng(42))
        b = op.crossover(p1, p2, np.random.default_rng(42))
        assert all(np.array_equal(x.genes, y.genes) for x, y in zip(a, b))
