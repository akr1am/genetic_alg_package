"""Mirrors the mandatory live demo (brief section 10): the exact same GeneticAlgorithm
class solves three problems with three different chromosome representations."""

import numpy as np
import pytest
from sklearn.datasets import make_classification

from ga_framework.chromosomes.binary import BinaryChromosome
from ga_framework.chromosomes.permutation import PermutationChromosome
from ga_framework.chromosomes.real import RealChromosome
from ga_framework.core.engine import GeneticAlgorithm
from ga_framework.core.stopping import MaxCriterion
from ga_framework.operators.crossover import OnePointCrossover, OrderCrossover, SBXCrossover
from ga_framework.operators.mutation import BitFlipMutation, GaussianMutation, SwapMutation
from ga_framework.operators.replacement import ElitistReplacement
from ga_framework.operators.selection import TournamentSelection
from ga_framework.problems.feature_selection import FeatureSelectionProblem
from ga_framework.problems.rosenbrock import RosenbrockProblem
from ga_framework.problems.tsp import TSPProblem


def _run(problem, crossover, mutation, generations, pop, pm, seed=0):
    return GeneticAlgorithm(
        problem=problem,
        selection=TournamentSelection(3),
        crossover=crossover,
        mutation=mutation,
        replacement=ElitistReplacement(0.05),
        stopping_criterion=MaxCriterion(generations),
        population_size=pop,
        crossover_prob=0.85,
        mutation_prob=pm,
        seed=seed,
    ).run()


def _assert_elitist_monotonic(history):
    assert all(b <= a + 1e-12 for a, b in zip(history, history[1:]))


def test_rosenbrock_real_chromosome():
    res = _run(RosenbrockProblem(dim=2), SBXCrossover(15.0), GaussianMutation(0.05), 60, 40, 0.2)
    assert isinstance(res.best_individual.chromosome, RealChromosome)
    _assert_elitist_monotonic(res.history_best)
    assert res.best_fitness < res.history_best[0]
    assert res.best_fitness < 1.0


def test_tsp_permutation_chromosome():
    coords = np.random.default_rng(1).uniform(0, 100, (12, 2))
    problem = TSPProblem.from_coordinates(coords)
    res = _run(problem, OrderCrossover(), SwapMutation(), 80, 50, 0.3)
    tour = res.best_individual.chromosome
    assert isinstance(tour, PermutationChromosome)
    assert sorted(tour.genes.tolist()) == list(range(12))
    _assert_elitist_monotonic(res.history_best)
    assert res.best_fitness < res.history_best[0]
    assert res.best_fitness == pytest.approx(problem.evaluate(tour))


def test_feature_selection_binary_chromosome():
    X, y = make_classification(
        n_samples=150, n_features=12, n_informative=3, n_redundant=0, random_state=0
    )
    problem = FeatureSelectionProblem(X, y, random_state=0)
    res = _run(problem, OnePointCrossover(), BitFlipMutation(), 10, 20, 1 / 12)
    mask = res.best_individual.chromosome
    assert isinstance(mask, BinaryChromosome)
    _assert_elitist_monotonic(res.history_best)
    assert 1 <= mask.genes.sum() <= 12
    assert res.best_fitness <= res.history_best[0]
