"""Tests for GA Variant 4 (Adaptive GA) and Variant 5 (Hybrid / Memetic GA)."""

import numpy as np
import pytest

from ga_framework.chromosomes.binary import BinaryChromosome
from ga_framework.chromosomes.permutation import PermutationChromosome
from ga_framework.chromosomes.real import RealChromosome
from ga_framework.core.adaptive import AdaptiveRateController
from ga_framework.core.engine import GeneticAlgorithm
from ga_framework.core.individual import Individual
from ga_framework.core.population import Population
from ga_framework.core.stopping import MaxCriterion
from ga_framework.operators.crossover import OrderCrossover, SBXCrossover
from ga_framework.operators.localSearch import (
    HillClimbingLocalSearch,
    LocalSearchOperator,
    TwoOptLocalSearch,
)
from ga_framework.operators.mutation import GaussianMutation, SwapMutation
from ga_framework.operators.replacement import ElitistReplacement
from ga_framework.operators.selection import TournamentSelection
from ga_framework.problems.rosenbrock import RosenbrockProblem
from ga_framework.problems.tsp import TSPProblem


def _pop_with_fitnesses(values: list[float]) -> Population:
    inds = [
        Individual(BinaryChromosome([1, 0, 1]), fitness=v)
        for v in values
    ]
    return Population(inds)


class TestAdaptiveRateController:
    def test_defaults_and_validation(self):
        ctrl = AdaptiveRateController()
        assert 0.0 <= ctrl.pc_min < ctrl.pc_max <= 1.0
        assert 0.0 <= ctrl.pm_min < ctrl.pm_max <= 1.0

        for kwargs in (
            dict(min_pc=0.9, max_pc=0.5),
            dict(min_pc=-0.1, max_pc=0.8),
            dict(min_pc=0.5, max_pc=1.1),
            dict(min_pm=0.5, max_pm=0.1),
            dict(min_pm=-0.1, max_pm=0.2),
        ):
            with pytest.raises(ValueError):
                AdaptiveRateController(**kwargs)

        with pytest.raises(TypeError):
            AdaptiveRateController(min_pc=True)

    def test_low_diversity_raises_pm_and_lowers_pc(self):
        ctrl = AdaptiveRateController(min_pc=0.6, max_pc=0.95, min_pm=0.01, max_pm=0.25)
        diverse = _pop_with_fitnesses([0.0, 10.0, 20.0, 30.0])
        stagnated = _pop_with_fitnesses([5.0, 5.0, 5.0, 5.0])

        pc_high, pm_low = ctrl.update(diverse)
        assert pc_high == pytest.approx(0.95)
        assert pm_low == pytest.approx(0.01)

        pc_low, pm_high = ctrl.update(stagnated)
        assert pc_low == pytest.approx(0.6)
        assert pm_high == pytest.approx(0.25)

    def test_reset_clears_initial_std(self):
        ctrl = AdaptiveRateController(min_pc=0.6, max_pc=0.9, min_pm=0.01, max_pm=0.2)
        ctrl.update(_pop_with_fitnesses([0.0, 100.0]))
        assert ctrl._initial_std is not None
        ctrl.reset()
        assert ctrl._initial_std is None

    def test_adaptive_ga_integration_and_history(self):
        ctrl = AdaptiveRateController(min_pc=0.6, max_pc=0.95, min_pm=0.02, max_pm=0.25)
        ga = GeneticAlgorithm(
            problem=RosenbrockProblem(dim=2),
            selection=TournamentSelection(3),
            crossover=SBXCrossover(15.0),
            mutation=GaussianMutation(0.05),
            replacement=ElitistReplacement(0.1),
            stopping_criterion=MaxCriterion(25),
            population_size=30,
            crossover_prob=0.85,
            mutation_prob=0.05,
            seed=42,
            rate_adapter=ctrl,
        )
        r1 = ga.run()
        r2 = ga.run()

        assert len(r1.history_pc) == r1.generations_run + 1
        assert len(r1.history_pm) == r1.generations_run + 1
        # After gen 0, adapted rates must stay inside the controller bounds
        assert all(0.6 <= pc <= 0.95 for pc in r1.history_pc[1:])
        assert all(0.02 <= pm <= 0.25 for pm in r1.history_pm[1:])
        # Reproducibility across repeated runs (verifies reset())
        assert r1.best_fitness == pytest.approx(r2.best_fitness)
        assert r1.history_pm == r2.history_pm


class TestLocalSearchOperators:
    def test_cannot_instantiate_abstract_local_search(self):
        with pytest.raises(TypeError):
            LocalSearchOperator()

    def test_init_validation(self):
        with pytest.raises(ValueError):
            TwoOptLocalSearch(max_steps=0)
        with pytest.raises(ValueError):
            TwoOptLocalSearch(max_steps=True)
        with pytest.raises(ValueError):
            HillClimbingLocalSearch(step_size=0.0)
        with pytest.raises(ValueError):
            HillClimbingLocalSearch(step_size=-0.1)
        with pytest.raises(ValueError):
            HillClimbingLocalSearch(max_steps=0)

    def test_two_opt_improves_crossing_tour_and_preserves_validity(self):
        tsp = TSPProblem.from_coordinates([[0, 0], [1, 0], [1, 1], [0, 1]])
        # Crossing tour has length 2 + 2*sqrt(2) ~= 4.828; optimal is 4.0
        bad_tour = Individual(PermutationChromosome([0, 2, 1, 3]))
        bad_tour.fitness = tsp.evaluate(bad_tour.chromosome)

        refined = TwoOptLocalSearch(max_steps=30).refine(
            bad_tour, tsp, np.random.default_rng(0), minimize=True
        )
        assert isinstance(refined.chromosome, PermutationChromosome)
        assert sorted(refined.chromosome.genes.tolist()) == [0, 1, 2, 3]
        assert refined.fitness == pytest.approx(tsp.evaluate(refined.chromosome))
        assert refined.fitness <= bad_tour.fitness
        assert refined.fitness == pytest.approx(4.0)

    def test_two_opt_rejects_wrong_chromosome_type(self):
        tsp = TSPProblem.from_coordinates([[0, 0], [1, 0], [1, 1], [0, 1]])
        ind = Individual(BinaryChromosome([1, 0, 1, 0]), fitness=1.0)
        with pytest.raises(TypeError):
            TwoOptLocalSearch().refine(ind, tsp, np.random.default_rng(0))

    def test_hill_climbing_improves_rosenbrock_within_bounds(self):
        problem = RosenbrockProblem(dim=2, lower=-5.0, upper=5.0)
        start = Individual(RealChromosome([0.0, 0.0], -5.0, 5.0))
        start.fitness = problem.evaluate(start.chromosome)

        refined = HillClimbingLocalSearch(step_size=0.1, max_steps=100).refine(
            start, problem, np.random.default_rng(42), minimize=True
        )
        assert isinstance(refined.chromosome, RealChromosome)
        assert np.all((refined.chromosome.genes >= -5.0) & (refined.chromosome.genes <= 5.0))
        assert refined.fitness == pytest.approx(problem.evaluate(refined.chromosome))
        assert refined.fitness < start.fitness

    def test_hill_climbing_rejects_wrong_chromosome_type(self):
        problem = RosenbrockProblem(dim=2)
        ind = Individual(BinaryChromosome([1, 0]), fitness=1.0)
        with pytest.raises(TypeError):
            HillClimbingLocalSearch().refine(ind, problem, np.random.default_rng(0))

    def test_memetic_ga_on_tsp_and_rosenbrock(self):
        coords = np.random.default_rng(7).uniform(0, 100, (12, 2))
        tsp = TSPProblem.from_coordinates(coords)
        res_tsp = GeneticAlgorithm(
            problem=tsp,
            selection=TournamentSelection(3),
            crossover=OrderCrossover(),
            mutation=SwapMutation(),
            replacement=ElitistReplacement(0.05),
            stopping_criterion=MaxCriterion(20),
            population_size=24,
            mutation_prob=0.2,
            seed=1,
            local_search=TwoOptLocalSearch(max_steps=15),
        ).run()
        assert res_tsp.best_fitness < res_tsp.history_best[0]
        assert res_tsp.best_fitness == pytest.approx(tsp.evaluate(res_tsp.best_individual.chromosome))

        res_ros = GeneticAlgorithm(
            problem=RosenbrockProblem(dim=2),
            selection=TournamentSelection(3),
            crossover=SBXCrossover(15.0),
            mutation=GaussianMutation(0.05),
            replacement=ElitistReplacement(0.1),
            stopping_criterion=MaxCriterion(25),
            population_size=24,
            mutation_prob=0.15,
            seed=1,
            local_search=HillClimbingLocalSearch(step_size=0.05, max_steps=20),
        ).run()
        assert res_ros.best_fitness < res_ros.history_best[0]

    def test_engine_rejects_invalid_adapter_and_local_search_types(self):
        base = dict(
            problem=RosenbrockProblem(dim=2),
            selection=TournamentSelection(3),
            crossover=SBXCrossover(),
            mutation=GaussianMutation(),
            replacement=ElitistReplacement(),
            stopping_criterion=MaxCriterion(5),
        )
        with pytest.raises(TypeError):
            GeneticAlgorithm(**base, rate_adapter="not_an_adapter")
        with pytest.raises(TypeError):
            GeneticAlgorithm(**base, local_search="not_a_local_search")
