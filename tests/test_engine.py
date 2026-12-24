import numpy as np
import pytest

from ga_framework.chromosomes.binary import BinaryChromosome
from ga_framework.core.engine import GeneticAlgorithm
from ga_framework.core.result import OptimizationResult
from ga_framework.core.stopping import (
    MaxCriterion,
    StagnationCriterion,
    TargetFitness,
)
from ga_framework.operators.crossover import (
    BLXAlphaCrossover,
    OnePointCrossover,
    SBXCrossover,
)
from ga_framework.operators.mutation import (
    BitFlipMutation,
    GaussianMutation,
    PolynomialMutation,
)
from ga_framework.operators.replacement import (
    ElitistReplacement,
    GenerationalReplacement,
    SteadyStateReplacement,
)
from ga_framework.operators.selection import (
    RankSelection,
    RouletteWheelSelection,
    SUSSelection,
    TournamentSelection,
)
from ga_framework.problems.base import Problem
from ga_framework.problems.rosenbrock import RosenbrockProblem


class _CountingRosenbrock(RosenbrockProblem):
    """Rosenbrock wrapper that counts evaluate() calls."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.eval_count = 0

    def evaluate(self, chromosome):
        self.eval_count += 1
        return super().evaluate(chromosome)


class _OneMaxProblem(Problem):
    """Simple binary maximization problem for testing minimize=False."""

    def __init__(self, length: int = 16):
        self.length = length

    def create_random_chromosome(self, rng):
        return BinaryChromosome(rng.integers(0, 2, size=self.length))

    def evaluate(self, chromosome):
        return float(np.sum(chromosome.genes))


def _default_engine(**overrides) -> GeneticAlgorithm:
    params = dict(
        problem=RosenbrockProblem(dim=2),
        selection=TournamentSelection(3),
        crossover=SBXCrossover(eta_c=15.0),
        mutation=GaussianMutation(sigma=0.05),
        replacement=ElitistReplacement(0.1),
        stopping_criterion=MaxCriterion(10),
        population_size=20,
        crossover_prob=0.85,
        mutation_prob=0.1,
        minimize=True,
        seed=42,
    )
    params.update(overrides)
    return GeneticAlgorithm(**params)


class TestEngine:
    def test_init_validation(self):
        bad_types = [
            {"problem": "bad"},
            {"selection": "bad"},
            {"crossover": "bad"},
            {"mutation": "bad"},
            {"replacement": "bad"},
            {"stopping_criterion": "bad"},
            {"population_size": True},
            {"crossover_prob": True},
            {"mutation_prob": "0.1"},
            {"minimize": 1},
            {"seed": 3.14},
        ]
        for kwargs in bad_types:
            with pytest.raises(TypeError):
                _default_engine(**kwargs)

        bad_values = [
            {"population_size": 1},
            {"crossover_prob": -0.1},
            {"crossover_prob": 1.1},
            {"mutation_prob": float("nan")},
        ]
        for kwargs in bad_values:
            with pytest.raises(ValueError):
                _default_engine(**kwargs)

    def test_result_structure_determinism_and_elitism(self):
        r1 = _default_engine(seed=123, stopping_criterion=MaxCriterion(15)).run()
        r2 = _default_engine(seed=123, stopping_criterion=MaxCriterion(15)).run()

        assert isinstance(r1, OptimizationResult)
        assert r1.generations_run == 15
        assert r1.elapsed_time >= 0.0
        assert r1.best_fitness == r1.best_individual.fitness == r1.history_best[-1]
        assert len(r1.history_best) == 16
        assert len(r1.history_mean) == 16
        assert len(r1.history_diversity) == 16

        # Reproducible with same seed
        assert r1.best_fitness == r2.best_fitness
        np.testing.assert_array_equal(
            r1.best_individual.chromosome.genes, r2.best_individual.chromosome.genes
        )

        # Elitism guarantees non-increasing best fitness
        for prev, curr in zip(r1.history_best, r1.history_best[1:]):
            assert curr <= prev + 1e-12

    def test_all_selection_and_replacement_operators_work_with_engine(self):
        for sel in (
            RouletteWheelSelection(),
            SUSSelection(),
            TournamentSelection(3),
            RankSelection(),
        ):
            res = _default_engine(selection=sel, population_size=12, stopping_criterion=MaxCriterion(5)).run()
            assert res.generations_run == 5
            assert np.isfinite(res.best_fitness)

        for rep in (
            GenerationalReplacement(),
            ElitistReplacement(0.1),
            SteadyStateReplacement(2),
            SteadyStateReplacement(3),
        ):
            res = _default_engine(replacement=rep, population_size=11, stopping_criterion=MaxCriterion(5)).run()
            assert res.generations_run == 5
            assert np.isfinite(res.best_fitness)

    def test_steady_state_and_fitness_reuse_evaluation_counts(self):
        # Steady-state should only evaluate num_replace offspring per generation
        p_ss = _CountingRosenbrock(dim=2)
        _default_engine(
            problem=p_ss,
            replacement=SteadyStateReplacement(num_replace=2),
            population_size=20,
            crossover_prob=1.0,
            mutation_prob=0.5,
            stopping_criterion=MaxCriterion(5),
        ).run()
        assert p_ss.eval_count == 20 + 5 * 2

        # With crossover_prob=0 and mutation_prob=0, offspring reuse parent fitness
        p_reuse = _CountingRosenbrock(dim=2)
        _default_engine(
            problem=p_reuse,
            population_size=15,
            crossover_prob=0.0,
            mutation_prob=0.0,
            stopping_criterion=MaxCriterion(5),
        ).run()
        assert p_reuse.eval_count == 15

    def test_stopping_criteria_target_and_stagnation(self):
        res_zero = _default_engine(
            stopping_criterion=TargetFitness(max_generations=50, target_fitness=1e9)
        ).run()
        assert res_zero.generations_run == 0

        res_target = _default_engine(
            population_size=40,
            stopping_criterion=TargetFitness(max_generations=200, target_fitness=1.0),
        ).run()
        assert res_target.best_fitness <= 1.0
        assert res_target.generations_run < 200

        crit = StagnationCriterion(patience=3, max_generations=50)
        engine = _default_engine(crossover_prob=0.0, mutation_prob=0.0, stopping_criterion=crit)
        r1 = engine.run()
        r2 = engine.run()
        assert r1.generations_run == 3
        assert r2.generations_run == 3

    def test_maximize_mode_with_binary_problem(self):
        engine = GeneticAlgorithm(
            problem=_OneMaxProblem(length=16),
            selection=TournamentSelection(3),
            crossover=OnePointCrossover(),
            mutation=BitFlipMutation(),
            replacement=ElitistReplacement(0.1),
            stopping_criterion=TargetFitness(max_generations=80, target_fitness=16.0),
            population_size=30,
            crossover_prob=0.85,
            mutation_prob=1.0 / 16.0,
            minimize=False,
            seed=42,
        )
        res = engine.run()
        assert res.best_fitness == 16.0

    def test_rosenbrock_2d_convergence(self):
        engine = GeneticAlgorithm(
            problem=RosenbrockProblem(dim=2, lower=-5.0, upper=5.0),
            selection=TournamentSelection(3),
            crossover=BLXAlphaCrossover(alpha=0.5),
            mutation=PolynomialMutation(eta_m=20.0),
            replacement=ElitistReplacement(0.05),
            stopping_criterion=MaxCriterion(150),
            population_size=100,
            crossover_prob=0.85,
            mutation_prob=0.2,
            minimize=True,
            seed=42,
        )
        res = engine.run()
        print(
            f"\nRosenbrock 2D | Gen 0: {res.history_best[0]:.6f} -> "
            f"Final: {res.best_fitness:.6e} | Best x: {res.best_individual.chromosome.genes} | "
            f"Gens: {res.generations_run} | Time: {res.elapsed_time:.3f}s"
        )
        assert res.best_fitness < 1e-2
        assert res.best_fitness < res.history_best[0]
        np.testing.assert_allclose(res.best_individual.chromosome.genes, [1.0, 1.0], atol=0.15)
