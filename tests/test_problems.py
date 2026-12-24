import numpy as np
import pytest

from ga_framework.chromosomes.binary import BinaryChromosome
from ga_framework.chromosomes.real import RealChromosome
from ga_framework.problems.base import Problem
from ga_framework.problems.rosenbrock import RosenbrockProblem


class TestProblemABC:
    def test_cannot_instantiate_abstract_problem(self):
        with pytest.raises(TypeError):
            Problem()


class TestRosenbrock:
    def test_init_and_validation(self):
        p = RosenbrockProblem()
        assert (p.dim, p.lower, p.upper) == (2, -5.0, 5.0)

        p2 = RosenbrockProblem(dim=5, upper=10.0, lower=-10.0)
        assert (p2.dim, p2.lower, p2.upper) == (5, -10.0, 10.0)

        invalid_cases = [
            {"dim": 1},
            {"dim": True},
            {"dim": 2.5},
            {"lower": 5.0, "upper": 5.0},
            {"lower": 6.0, "upper": 5.0},
            {"lower": "a", "upper": 5.0},
            {"lower": float("nan"), "upper": 5.0},
            {"lower": -5.0, "upper": float("inf")},
        ]
        for kwargs in invalid_cases:
            with pytest.raises(ValueError):
                RosenbrockProblem(**kwargs)

    def test_create_random_chromosome_seeded_and_within_bounds(self):
        p = RosenbrockProblem(dim=4, lower=-2.0, upper=3.0)
        c1 = p.create_random_chromosome(np.random.default_rng(42))
        c2 = p.create_random_chromosome(np.random.default_rng(42))
        assert isinstance(c1, RealChromosome)
        assert c1.length == 4
        assert np.all((c1.genes >= -2.0) & (c1.genes <= 3.0))
        assert np.array_equal(c1.genes, c2.genes)

    def test_evaluate_known_values_and_global_minimum(self):
        p2 = RosenbrockProblem(dim=2)
        assert p2.evaluate(RealChromosome([1.0, 1.0], -5.0, 5.0)) == pytest.approx(0.0)
        assert p2.evaluate(RealChromosome([0.0, 0.0], -5.0, 5.0)) == pytest.approx(1.0)
        assert p2.evaluate(RealChromosome([2.0, 4.0], -5.0, 5.0)) == pytest.approx(1.0)
        assert p2.evaluate(RealChromosome([-1.0, 1.0], -5.0, 5.0)) == pytest.approx(4.0)

        p5 = RosenbrockProblem(dim=5)
        assert p5.evaluate(RealChromosome(np.ones(5), -5.0, 5.0)) == pytest.approx(0.0)

    def test_evaluate_rejects_wrong_type_and_length(self):
        p = RosenbrockProblem(dim=3)
        with pytest.raises(TypeError):
            p.evaluate(BinaryChromosome([1, 0, 1]))
        with pytest.raises(ValueError):
            p.evaluate(RealChromosome([1.0, 1.0], -5.0, 5.0))
