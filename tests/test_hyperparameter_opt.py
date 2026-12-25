"""Tests for Application C2 (HyperparameterOptimizationProblem) and IntegerHillClimbingLocalSearch."""

import numpy as np
import pytest
from sklearn.datasets import load_breast_cancer

from ga_framework.chromosomes.binary import BinaryChromosome
from ga_framework.chromosomes.integer import IntegerChromosome
from ga_framework.core.engine import GeneticAlgorithm
from ga_framework.core.individual import Individual
from ga_framework.core.stopping import MaxCriterion
from ga_framework.operators.crossover import UniformCrossover
from ga_framework.operators.localSearch import IntegerHillClimbingLocalSearch
from ga_framework.operators.mutation import RandomResettingMutation
from ga_framework.operators.replacement import ElitistReplacement
from ga_framework.operators.selection import TournamentSelection
from ga_framework.problems.hyperparameter_opt import HyperparameterOptimizationProblem


@pytest.fixture(scope="module")
def data():
    X, y = load_breast_cancer(return_X_y=True)
    return X, y


@pytest.fixture(scope="module")
def problem(data):
    X, y = data
    return HyperparameterOptimizationProblem(X, y, cv_splits=5, test_size=0.2, random_state=42)


class TestHyperparameterOptimizationProblem:
    def test_init_and_split(self, problem, data):
        X, _ = data
        assert problem.n_params == 5
        assert len(problem.X_train) + len(problem.X_test) == len(X)
        assert problem.cv_splits == 5

    @pytest.mark.parametrize(
        "kwargs",
        [
            dict(cv_splits=1),
            dict(cv_splits=True),
            dict(test_size=0.0),
            dict(test_size=1.0),
            dict(test_size=True),
            dict(random_state=True),
        ],
    )
    def test_invalid_parameters_rejected(self, data, kwargs):
        X, y = data
        with pytest.raises(ValueError):
            HyperparameterOptimizationProblem(X, y, **kwargs)

    def test_invalid_data_shapes_rejected(self, data):
        X, y = data
        with pytest.raises(ValueError):
            HyperparameterOptimizationProblem(X[:, 0], y)
        with pytest.raises(ValueError):
            HyperparameterOptimizationProblem(X, y.reshape(-1, 1))
        with pytest.raises(ValueError):
            HyperparameterOptimizationProblem(X, y[:-1])

    def test_random_chromosome_bounds_and_reproducibility(self, problem):
        c1 = problem.create_random_chromosome(np.random.default_rng(7))
        c2 = problem.create_random_chromosome(np.random.default_rng(7))
        assert isinstance(c1, IntegerChromosome)
        assert c1.length == 5
        assert np.all((c1.genes >= problem.lower) & (c1.genes <= problem.upper))
        assert np.array_equal(c1.genes, c2.genes)

    def test_decode_mapping(self, problem):
        chrom = IntegerChromosome([6, 4, 2, 1, 2], problem.lower, problem.upper)
        params = problem.decode(chrom)
        assert params == {
            "max_depth": 6,
            "min_samples_split": 4,
            "min_samples_leaf": 2,
            "criterion": "entropy",
            "max_features": "log2",
        }

        chrom_none = IntegerChromosome([3, 2, 1, 0, 0], problem.lower, problem.upper)
        assert problem.decode(chrom_none)["max_features"] is None
        assert problem.decode(chrom_none)["criterion"] == "gini"

    def test_evaluate_range_and_caching(self, problem):
        chrom = IntegerChromosome([5, 4, 2, 2, 0], problem.lower, problem.upper)
        error = problem.evaluate(chrom)
        assert 0.0 <= error <= 1.0
        assert chrom.genes.tobytes() in problem._cache
        assert problem.evaluate(chrom.copy()) == error

    def test_evaluate_rejects_wrong_type_and_length(self, problem):
        with pytest.raises(TypeError):
            problem.evaluate(BinaryChromosome([1, 0, 1, 0, 1]))
        with pytest.raises(ValueError):
            problem.evaluate(IntegerChromosome([1, 2, 1], [1, 2, 1], [5, 5, 5]))

    def test_baseline_and_test_evaluation(self, problem):
        baseline = problem.evaluate_baseline()
        assert 0.0 <= baseline["cv_accuracy"] <= 1.0
        assert 0.0 <= baseline["test_accuracy"] <= 1.0

        chrom = IntegerChromosome([4, 5, 2, 1, 0], problem.lower, problem.upper)
        tuned = problem.evaluate_on_test(chrom)
        assert tuned["cv_accuracy"] == pytest.approx(1.0 - problem.evaluate(chrom))
        assert 0.0 <= tuned["test_accuracy"] <= 1.0


class TestIntegerHillClimbingAndIntegration:
    def test_validation_and_type_check(self, problem):
        with pytest.raises(ValueError):
            IntegerHillClimbingLocalSearch(max_steps=0)
        with pytest.raises(ValueError):
            IntegerHillClimbingLocalSearch(max_steps=True)

        bad_ind = Individual(BinaryChromosome([1, 0, 1, 0, 1]), fitness=0.5)
        with pytest.raises(TypeError):
            IntegerHillClimbingLocalSearch().refine(bad_ind, problem, np.random.default_rng(0))

    def test_refine_never_worsens_and_respects_bounds(self, problem):
        start_chrom = problem.create_random_chromosome(np.random.default_rng(3))
        start_ind = Individual(start_chrom, fitness=problem.evaluate(start_chrom))

        refined = IntegerHillClimbingLocalSearch(max_steps=8).refine(
            start_ind, problem, np.random.default_rng(3), minimize=True
        )
        assert isinstance(refined.chromosome, IntegerChromosome)
        assert np.all((refined.chromosome.genes >= problem.lower) & (refined.chromosome.genes <= problem.upper))
        assert refined.fitness <= start_ind.fitness + 1e-12
        assert refined.fitness == pytest.approx(problem.evaluate(refined.chromosome))

    def test_elitist_and_memetic_ga_run_on_c2(self, problem):
        common = dict(
            problem=problem,
            selection=TournamentSelection(3),
            crossover=UniformCrossover(),
            mutation=RandomResettingMutation(),
            replacement=ElitistReplacement(0.1),
            stopping_criterion=MaxCriterion(5),
            population_size=10,
            mutation_prob=0.25,
            seed=0,
        )
        res_elitist = GeneticAlgorithm(**common).run()
        assert isinstance(res_elitist.best_individual.chromosome, IntegerChromosome)
        assert res_elitist.best_fitness <= res_elitist.history_best[0]

        res_memetic = GeneticAlgorithm(
            **common,
            local_search=IntegerHillClimbingLocalSearch(max_steps=4),
        ).run()
        assert isinstance(res_memetic.best_individual.chromosome, IntegerChromosome)
        assert res_memetic.best_fitness <= res_memetic.history_best[0]
