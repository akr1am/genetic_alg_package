import numpy as np
import pytest

from ga_framework.chromosomes.binary import BinaryChromosome
from ga_framework.chromosomes.permutation import PermutationChromosome
from ga_framework.problems.tsp import TSPProblem


def _square_problem() -> TSPProblem:
    # 4 cities on the corners of a unit square -> optimal tour length is 4
    return TSPProblem.from_coordinates([[0, 0], [1, 0], [1, 1], [0, 1]])


class TestTSPProblem:
    def test_known_tour_lengths(self):
        p = _square_problem()
        assert p.n_cities == 4
        assert p.evaluate(PermutationChromosome([0, 1, 2, 3])) == pytest.approx(4.0)
        # crossing tour uses both diagonals: 1 + sqrt(2) + 1 + sqrt(2)
        assert p.evaluate(PermutationChromosome([0, 2, 1, 3])) == pytest.approx(2 + 2 * np.sqrt(2))

    def test_tour_is_cyclic_and_rotation_invariant(self):
        p = TSPProblem.from_coordinates(np.random.default_rng(0).uniform(0, 10, (8, 2)))
        tour = np.array([3, 1, 7, 0, 5, 2, 6, 4])
        base = p.evaluate(PermutationChromosome(tour))
        assert p.evaluate(PermutationChromosome(np.roll(tour, 3))) == pytest.approx(base)
        assert p.evaluate(PermutationChromosome(tour[::-1].copy())) == pytest.approx(base)

    def test_random_chromosome_is_valid_and_reproducible(self):
        p = _square_problem()
        c1 = p.create_random_chromosome(np.random.default_rng(5))
        c2 = p.create_random_chromosome(np.random.default_rng(5))
        assert isinstance(c1, PermutationChromosome)
        assert sorted(c1.genes.tolist()) == [0, 1, 2, 3]
        assert np.array_equal(c1.genes, c2.genes)

    def test_distance_matrix_is_read_only_copy(self):
        m = np.array([[0, 1, 2], [1, 0, 3], [2, 3, 0]], dtype=float)
        p = TSPProblem(m)
        m[0, 1] = 99.0
        assert p.distance_matrix[0, 1] == 1.0
        with pytest.raises(ValueError):
            p.distance_matrix[0, 1] = 5.0

    @pytest.mark.parametrize(
        "matrix",
        [
            np.zeros((3, 4)),                  # not square
            np.zeros((2, 2)),                  # fewer than 3 cities
            np.array([[0, 1, np.inf], [1, 0, 1], [1, 1, 0]]),  # non-finite
            np.array([[0, -1, 1], [1, 0, 1], [1, 1, 0]]),      # negative
        ],
    )
    def test_invalid_distance_matrix_rejected(self, matrix):
        with pytest.raises(ValueError):
            TSPProblem(matrix)

    def test_invalid_coordinates_rejected(self):
        with pytest.raises(ValueError):
            TSPProblem.from_coordinates([[0, 0, 0], [1, 1, 1], [2, 2, 2]])
        with pytest.raises(ValueError):
            TSPProblem.from_coordinates([[0, 0], [1, 1]])

    def test_evaluate_rejects_wrong_type_and_length(self):
        p = _square_problem()
        with pytest.raises(TypeError):
            p.evaluate(BinaryChromosome([1, 0, 1, 0]))
        with pytest.raises(ValueError):
            p.evaluate(PermutationChromosome([0, 1, 2]))
