import numpy as np
import pytest

from ga_framework.chromosomes.binary import BinaryChromosome
from ga_framework.chromosomes.integer import IntegerChromosome
from ga_framework.chromosomes.permutation import PermutationChromosome
from ga_framework.chromosomes.real import RealChromosome
from ga_framework.core.individual import Individual
from ga_framework.operators.base import (
    CrossoverOperator,
    MutationOperator,
    ReplacementStrategy,
    SelectionOperator,
)
from ga_framework.operators.mutation import (
    BitFlipMutation,
    GaussianMutation,
    InsertionMutation,
    PolynomialMutation,
    RandomResettingMutation,
    SwapMutation,
    UniformMutation,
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


def _make_population(fitnesses):
    return [
        Individual(BinaryChromosome([i % 2, (i + 1) % 2, 1]), fitness=f)
        for i, f in enumerate(fitnesses)
    ]


def test_operator_abcs_cannot_be_instantiated():
    for cls in (SelectionOperator, CrossoverOperator, MutationOperator, ReplacementStrategy):
        with pytest.raises(TypeError):
            cls()


# --- Selection tests ---


def test_roulette_probabilities_and_selection():
    sel = RouletteWheelSelection()
    np.testing.assert_allclose(
        sel.find_probability(_make_population([10.0, 20.0, 70.0]), minimize=True),
        [60.0 / 110.0, 50.0 / 110.0, 0.0],
    )
    np.testing.assert_allclose(
        sel.find_probability(_make_population([-50.0, -10.0, 5.0]), minimize=False),
        [0.0, 40.0 / 95.0, 55.0 / 95.0],
    )
    np.testing.assert_allclose(
        sel.find_probability(_make_population([5.0, 5.0, 5.0]), minimize=True),
        [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0],
    )

    pop = _make_population([1.0, 10.0, 100.0])
    min_parents = sel.select(pop, num_parents=300, rng=np.random.default_rng(7), minimize=True)
    assert sum(1 for p in min_parents if p.fitness == 1.0) > 120
    assert sum(1 for p in min_parents if p.fitness == 100.0) == 0


def test_sus_selection_fairness_and_bounds():
    sel = SUSSelection()
    # Equal fitness -> exact uniform counts
    eq_pop = [Individual(BinaryChromosome([i // 2, i % 2, 1]), fitness=5.0) for i in range(4)]
    parents = sel.select(eq_pop, num_parents=4, rng=np.random.default_rng(42), minimize=True)
    genes = [tuple(p.chromosome.genes.tolist()) for p in parents]
    for orig in eq_pop:
        assert genes.count(tuple(orig.chromosome.genes.tolist())) == 1

    # Unequal fitness -> floor/ceil bounds
    pop = _make_population([10.0, 20.0, 70.0])
    probs = [60.0 / 110.0, 50.0 / 110.0, 0.0]
    chosen = sel.select(pop, num_parents=20, rng=np.random.default_rng(3), minimize=True)
    assert len(chosen) == 20
    fitnesses = [p.fitness for p in chosen]
    for ind, prob in zip(pop, probs):
        assert int(np.floor(20 * prob)) <= fitnesses.count(ind.fitness) <= int(np.ceil(20 * prob))


def test_tournament_selection_pressure_clamping_and_validation():
    for bad in (0, -3, 2.5, True, "3"):
        with pytest.raises(ValueError):
            TournamentSelection(bad)

    pop = _make_population([-5.0, -10.0, 2.0, 8.0])
    # tournament_size >= len(pop) always picks optimum
    full = TournamentSelection(10)
    assert all(p.fitness == -10.0 for p in full.select(pop, 5, np.random.default_rng(1), minimize=True))
    assert all(p.fitness == 8.0 for p in full.select(pop, 5, np.random.default_rng(1), minimize=False))

    # Selection pressure with tournament_size=3
    t3 = TournamentSelection(3)
    res = t3.select(pop, 300, np.random.default_rng(7), minimize=True)
    assert sum(1 for p in res if p.fitness == -10.0) > 140


def test_rank_selection_super_individual_immunity_and_direction():
    sel = RankSelection()
    pop = _make_population([1.0, 2.0, 1e9])
    parents = sel.select(pop, num_parents=600, rng=np.random.default_rng(42), minimize=False)
    # Ranks [1, 2, 3] -> best gets prob 3/6 = 0.5, NOT ~1.0
    best_count = sum(1 for p in parents if p.fitness == 1e9)
    assert 240 < best_count < 360

    min_pop = _make_population([-5.0, -10.0, -2.0])
    min_parents = sel.select(min_pop, num_parents=400, rng=np.random.default_rng(7), minimize=True)
    assert sum(1 for p in min_parents if p.fitness == -10.0) > sum(
        1 for p in min_parents if p.fitness == -2.0
    )


def test_all_selections_copies_determinism_and_validation():
    pop = _make_population([1.0, 5.0, 9.0])
    uneval = [Individual(BinaryChromosome([0, 1]), fitness=1.0), Individual(BinaryChromosome([1, 0]))]

    for sel in (RouletteWheelSelection(), SUSSelection(), TournamentSelection(2), RankSelection()):
        p1 = sel.select(pop, 6, np.random.default_rng(42), minimize=True)
        p2 = sel.select(pop, 6, np.random.default_rng(42), minimize=True)
        assert len(p1) == 6
        assert [i.fitness for i in p1] == [i.fitness for i in p2]
        assert all(p is not orig for p in p1 for orig in pop)

        with pytest.raises(ValueError):
            sel.select([], 2, np.random.default_rng(0))
        with pytest.raises(ValueError):
            sel.select(pop, 0, np.random.default_rng(0))
        with pytest.raises(ValueError):
            sel.select(uneval, 2, np.random.default_rng(0))


# --- Replacement tests ---


def test_generational_replacement():
    rep = GenerationalReplacement()
    pop = _make_population([10.0, 20.0, 30.0])
    offspring = _make_population([5.0, 15.0, 25.0, 35.0])

    next_gen = rep.replace(pop, offspring, minimize=True)
    assert [ind.fitness for ind in next_gen] == [5.0, 15.0, 25.0]
    assert all(ind is not orig for ind in next_gen for orig in offspring)

    with pytest.raises(ValueError):
        rep.replace(pop, _make_population([1.0, 2.0]))
    with pytest.raises(ValueError):
        rep.replace([], offspring)


def test_elitist_replacement():
    for bad_rate in (-0.1, 1.0, float("nan"), True, "0.1"):
        with pytest.raises(ValueError):
            ElitistReplacement(bad_rate)

    rep = ElitistReplacement(elitism_rate=0.4)  # 2 elites in pop of 5
    pop = _make_population([50.0, -5.0, 20.0, 10.0, 30.0])
    offspring = _make_population([40.0, 2.0, 15.0, 60.0, 8.0])

    min_next = rep.replace(pop, offspring, minimize=True)
    assert sorted(ind.fitness for ind in min_next) == [-5.0, 2.0, 8.0, 10.0, 15.0]

    max_next = rep.replace(pop, offspring, minimize=False)
    assert sorted(ind.fitness for ind in max_next) == [15.0, 30.0, 40.0, 50.0, 60.0]

    with pytest.raises(ValueError):
        rep.replace(pop, _make_population([1.0, 2.0]))


def test_steady_state_replacement():
    for bad_k in (0, -2, 1.5, True, "2"):
        with pytest.raises(ValueError):
            SteadyStateReplacement(bad_k)

    rep = SteadyStateReplacement(num_replace=2)
    pop = _make_population([10.0, 50.0, -5.0, 30.0, 20.0])

    min_next = rep.replace(pop, _make_population([100.0, 1.0]), minimize=True)
    assert sorted(ind.fitness for ind in min_next) == [-5.0, 1.0, 10.0, 20.0, 100.0]

    max_next = rep.replace(pop, _make_population([1.0, 60.0, 40.0]), minimize=False)
    assert sorted(ind.fitness for ind in max_next) == [20.0, 30.0, 40.0, 50.0, 60.0]

    with pytest.raises(ValueError):
        rep.replace(pop, [])


# --- Mutation tests ---


def test_bit_flip_mutation():
    mut = BitFlipMutation()
    chrom = BinaryChromosome([0, 1, 0, 1, 1])

    same = mut.mutate(chrom, np.random.default_rng(42), mutation_prob=0.0)
    assert same is not chrom
    np.testing.assert_array_equal(same.genes, [0, 1, 0, 1, 1])

    flipped = mut.mutate(chrom, np.random.default_rng(42), mutation_prob=1.0)
    np.testing.assert_array_equal(flipped.genes, [1, 0, 1, 0, 0])

    with pytest.raises(TypeError):
        mut.mutate(PermutationChromosome([0, 1, 2]), np.random.default_rng(0), 0.5)
    with pytest.raises(ValueError):
        mut.mutate(chrom, np.random.default_rng(0), 1.5)


def test_random_resetting_mutation():
    mut = RandomResettingMutation()
    chrom = IntegerChromosome([2, 5, 3], lower=[0, 5, -2], upper=[4, 5, 6])

    same = mut.mutate(chrom, np.random.default_rng(42), mutation_prob=0.0)
    np.testing.assert_array_equal(same.genes, [2, 5, 3])

    rng = np.random.default_rng(42)
    for _ in range(20):
        res = mut.mutate(chrom, rng, mutation_prob=1.0)
        assert isinstance(res, IntegerChromosome)
        assert np.all((res.genes >= chrom.lower) & (res.genes <= chrom.upper))
        assert res.genes[1] == 5

    with pytest.raises(TypeError):
        mut.mutate(BinaryChromosome([0, 1]), np.random.default_rng(0), 0.5)


def test_permutation_mutations_swap_and_insertion():
    chrom = PermutationChromosome([0, 1, 2, 3, 4])
    tiny = PermutationChromosome([0])

    for mut in (SwapMutation(), InsertionMutation()):
        same = mut.mutate(chrom, np.random.default_rng(42), mutation_prob=0.0)
        assert same is not chrom and isinstance(same, PermutationChromosome)
        np.testing.assert_array_equal(same.genes, chrom.genes)

        changed = mut.mutate(chrom, np.random.default_rng(42), mutation_prob=1.0)
        assert isinstance(changed, PermutationChromosome)
        assert not np.array_equal(changed.genes, chrom.genes)

        np.testing.assert_array_equal(
            mut.mutate(tiny, np.random.default_rng(0), mutation_prob=1.0).genes, [0]
        )
        with pytest.raises(TypeError):
            mut.mutate(BinaryChromosome([0, 1]), np.random.default_rng(0), 0.5)


def test_real_mutations_gaussian_polynomial_and_uniform():
    chrom = RealChromosome([0.0, 2.0, 5.0], lower=[-5.0, 2.0, 0.0], upper=[5.0, 2.0, 10.0])

    for bad in (0, -0.1, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            GaussianMutation(bad)
        with pytest.raises(ValueError):
            PolynomialMutation(bad)

    for mut in (GaussianMutation(0.2), PolynomialMutation(20.0), UniformMutation()):
        same = mut.mutate(chrom, np.random.default_rng(42), mutation_prob=0.0)
        assert same is not chrom
        np.testing.assert_allclose(same.genes, chrom.genes)

        res = mut.mutate(chrom, np.random.default_rng(42), mutation_prob=1.0)
        assert isinstance(res, RealChromosome)
        assert np.all((res.genes >= chrom.lower) & (res.genes <= chrom.upper))
        assert res.genes[1] == 2.0  # fixed gene (lower == upper)

        with pytest.raises(TypeError):
            mut.mutate(BinaryChromosome([0, 1]), np.random.default_rng(0), 0.5)
        with pytest.raises(ValueError):
            mut.mutate(chrom, np.random.default_rng(0), -0.1)
