import numpy as np

from ga_framework.chromosomes.permutation import PermutationChromosome
from ga_framework.problems.base import Problem


class TSPProblem(Problem):
    def __init__(self, distance_matrix: np.ndarray):
        matrix = np.asarray(distance_matrix, dtype=np.float64)

        if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
            raise ValueError("distance_matrix must be a square 2D array of shape (n_cities, n_cities)")
        if matrix.shape[0] < 3:
            raise ValueError("TSP requires at least 3 cities")
        if not np.all(np.isfinite(matrix)):
            raise ValueError("distance_matrix must contain only finite numbers")
        if np.any(matrix < 0):
            raise ValueError("distance_matrix cannot contain negative distances")

        self.distance_matrix = matrix.copy()
        self.distance_matrix.flags.writeable = False
        self.n_cities = matrix.shape[0]

    @classmethod
    def from_coordinates(cls, coordinates: np.ndarray) -> "TSPProblem":
        """Build a TSPProblem from 2D city coordinates of shape (n_cities, 2)."""
        coords = np.asarray(coordinates, dtype=np.float64)
        if coords.ndim != 2 or coords.shape[1] != 2:
            raise ValueError("coordinates must be a 2D array of shape (n_cities, 2)")
        if coords.shape[0] < 3:
            raise ValueError("TSP requires at least 3 cities")

        diff = coords[:, np.newaxis, :] - coords[np.newaxis, :, :]
        dist_matrix = np.linalg.norm(diff, axis=-1)
        return cls(dist_matrix)

    def create_random_chromosome(self, rng: np.random.Generator) -> PermutationChromosome:
        genes = rng.permutation(self.n_cities)
        return PermutationChromosome(genes)

    def evaluate(self, chromosome: PermutationChromosome) -> float:
        if not isinstance(chromosome, PermutationChromosome):
            raise TypeError("TSPProblem expects a PermutationChromosome")
        if chromosome.length != self.n_cities:
            raise ValueError(f"Expected chromosome length {self.n_cities}, got {chromosome.length}")

        tour = chromosome.genes
        next_cities = np.roll(tour, -1)
        return float(np.sum(self.distance_matrix[tour, next_cities]))