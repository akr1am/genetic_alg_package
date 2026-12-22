import numpy as np
import pytest

from ga_framework.chromosomes.real import RealChromosome
from ga_framework.core.individual import Individual
from ga_framework.core.population import Population
from ga_framework.core.results import OptimizationResult
from ga_framework.core.stopping import (
    MaxCriterion,
    StagnationCriterion,
    StoppingCriterion,
    TargetFitness,
)


def _make_pop(fitnesses: list[float | None]) -> Population:
    inds = [
        Individual(RealChromosome([float(i), 0.0], -10.0, 10.0), fitness=f)
        for i, f in enumerate(fitnesses)
    ]
    return Population(inds)


class TestPopulation:
    def test_init_validation(self):
        with pytest.raises(TypeError):
            Population(None)
        with pytest.raises(TypeError):
            Population("not a list")
        with pytest.raises(TypeError):
            Population([1, 2, 3])
        with pytest.raises(ValueError):
            Population([])

    def test_allows_unevaluated_until_fitness_methods_called(self):
        pop = _make_pop([1.0, None, 3.0])
        assert pop.length == 3
        assert len(pop) == 3
        assert len(list(pop)) == 3
        assert pop[0].fitness == 1.0
        assert pop[-1].fitness == 3.0

        with pytest.raises(ValueError):
            pop.best(minimize=True)
        with pytest.raises(ValueError):
            pop.worst(minimize=True)
        with pytest.raises(ValueError):
            pop.mean_fitness()
        with pytest.raises(ValueError):
            pop.median_fitness()
        with pytest.raises(ValueError):
            pop.std_fitness()

    def test_best_worst_and_stats(self):
        pop = _make_pop([5.0, -2.0, 10.0, 3.0])
        assert pop.best(minimize=True).fitness == -2.0
        assert pop.worst(minimize=True).fitness == 10.0
        assert pop.best(minimize=False).fitness == 10.0
        assert pop.worst(minimize=False).fitness == -2.0

        assert pop.mean_fitness() == pytest.approx(4.0)
        assert pop.median_fitness() == pytest.approx(4.0)
        assert pop.std_fitness() == pytest.approx(float(np.std([5.0, -2.0, 10.0, 3.0])))

    def test_copy_is_independent(self):
        pop = _make_pop([1.0, 2.0])
        clone = pop.copy()
        assert isinstance(clone, Population)
        assert clone is not pop
        assert clone.individuals[0] is not pop.individuals[0]
        clone.individuals[0].fitness = 99.0
        assert pop.individuals[0].fitness == 1.0


class TestOptimizationResult:
    def test_defaults_not_shared_across_instances(self):
        ind = Individual(RealChromosome([1.0, 1.0], -5.0, 5.0), fitness=0.0)
        r1 = OptimizationResult(ind, 0.0, 10, 0.1)
        r2 = OptimizationResult(ind, 0.0, 10, 0.1)
        r1.history_best.append(1.0)
        assert r2.history_best == []


class TestStoppingCriteria:
    def test_cannot_instantiate_abc(self):
        with pytest.raises(TypeError):
            StoppingCriterion()

    def test_max_criterion(self):
        with pytest.raises(ValueError):
            MaxCriterion(0)
        with pytest.raises(ValueError):
            MaxCriterion(-5)
        with pytest.raises(ValueError):
            MaxCriterion(True)

        pop = _make_pop([1.0, 2.0])
        crit = MaxCriterion(5)
        assert crit.should_stop(0, pop, minimize=True) is False
        assert crit.should_stop(4, pop, minimize=True) is False
        assert crit.should_stop(5, pop, minimize=True) is True

    def test_target_fitness_allows_zero_and_negative(self):
        with pytest.raises(ValueError):
            TargetFitness(0, 0.0)
        with pytest.raises(ValueError):
            TargetFitness(10, float("nan"))
        with pytest.raises(ValueError):
            TargetFitness(10, True)

        crit_min = TargetFitness(max_generations=10, target_fitness=0.0)
        assert crit_min.should_stop(1, _make_pop([0.5, 2.0]), minimize=True) is False
        assert crit_min.should_stop(1, _make_pop([0.0, 2.0]), minimize=True) is True
        assert crit_min.should_stop(10, _make_pop([5.0, 2.0]), minimize=True) is True

        crit_neg = TargetFitness(max_generations=10, target_fitness=-5.0)
        assert crit_neg.should_stop(1, _make_pop([-6.0, 0.0]), minimize=True) is True

        crit_max = TargetFitness(max_generations=10, target_fitness=10.0)
        assert crit_max.should_stop(1, _make_pop([9.0, 5.0]), minimize=False) is False
        assert crit_max.should_stop(1, _make_pop([10.0, 5.0]), minimize=False) is True

    def test_stagnation_criterion_and_reset(self):
        with pytest.raises(ValueError):
            StagnationCriterion(0, 10)
        with pytest.raises(ValueError):
            StagnationCriterion(3, 0)
        with pytest.raises(ValueError):
            StagnationCriterion(3, 10, tol=-1.0)

        crit = StagnationCriterion(patience=3, max_generations=20, tol=1e-6)
        assert crit.should_stop(0, _make_pop([10.0, 20.0]), minimize=True) is False
        assert crit.should_stop(1, _make_pop([10.0, 15.0]), minimize=True) is False  # stag 1
        assert crit.should_stop(2, _make_pop([5.0, 15.0]), minimize=True) is False   # improved -> 0
        assert crit.should_stop(3, _make_pop([5.0, 15.0]), minimize=True) is False   # stag 1
        assert crit.should_stop(4, _make_pop([5.0, 15.0]), minimize=True) is False   # stag 2
        assert crit.should_stop(5, _make_pop([5.0, 15.0]), minimize=True) is True    # stag 3

        crit.reset()
        assert crit.should_stop(0, _make_pop([5.0, 15.0]), minimize=True) is False
        assert crit.should_stop(20, _make_pop([1.0, 2.0]), minimize=True) is True
