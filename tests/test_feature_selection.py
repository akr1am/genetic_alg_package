import numpy as np
import pytest
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression

from ga_framework.chromosomes.binary import BinaryChromosome
from ga_framework.chromosomes.real import RealChromosome
from ga_framework.problems.feature_selection import FeatureSelectionProblem


@pytest.fixture(scope="module")
def data():
    X, y = make_classification(
        n_samples=200, n_features=10, n_informative=3, n_redundant=0,
        n_repeated=0, shuffle=False, random_state=0,
    )
    return X, y


@pytest.fixture(scope="module")
def problem(data):
    X, y = data
    return FeatureSelectionProblem(X, y, lam=0.05, random_state=0)


class TestFeatureSelectionProblem:
    def test_init_and_split(self, problem, data):
        X, _ = data
        assert problem.n_features == 10
        assert len(problem.X_train) + len(problem.X_val) == len(X)
        # scaler fitted on the training split only -> train columns have ~zero mean
        assert np.allclose(problem.X_train.mean(axis=0), 0.0, atol=1e-8)

    def test_random_chromosome_never_empty(self, problem):
        rng = np.random.default_rng(0)
        for _ in range(50):
            c = problem.create_random_chromosome(rng)
            assert isinstance(c, BinaryChromosome)
            assert c.length == 10
            assert c.genes.sum() >= 1

    def test_empty_mask_gets_worst_score(self, problem):
        empty = BinaryChromosome(np.zeros(10, dtype=int))
        assert problem.evaluate(empty) == pytest.approx(1.0 + problem.lam)
        assert problem.accuracy_of(empty) == 0.0

    def test_score_formula_matches_definition(self, problem):
        mask = np.array([1, 1, 1, 0, 0, 0, 0, 0, 0, 0])
        c = BinaryChromosome(mask)
        expected = (1.0 - problem.accuracy_of(c)) + problem.lam * (3 / 10)
        assert problem.evaluate(c) == pytest.approx(expected)

    def test_informative_subset_beats_noise_subset(self, problem):
        # with shuffle=False, the first 3 columns are the informative ones
        informative = BinaryChromosome([1, 1, 1, 0, 0, 0, 0, 0, 0, 0])
        noise = BinaryChromosome([0, 0, 0, 0, 0, 0, 0, 1, 1, 1])
        assert problem.evaluate(informative) < problem.evaluate(noise)

    def test_cache_returns_same_value(self, problem):
        c = BinaryChromosome([1, 0, 1, 0, 1, 0, 1, 0, 1, 0])
        first = problem.evaluate(c)
        assert c.genes.tobytes() in problem._cache
        assert problem.evaluate(c.copy()) == first

    def test_baseline_accuracy_in_range(self, problem):
        acc = problem.evaluate_baseline()
        assert 0.0 <= acc <= 1.0
        assert acc > 0.5  # better than chance on a balanced binary problem

    def test_user_model_is_not_mutated(self, data):
        X, y = data
        user_model = LogisticRegression(max_iter=200)
        p = FeatureSelectionProblem(X, y, model=user_model)
        p.evaluate(BinaryChromosome(np.ones(10, dtype=int)))
        assert not hasattr(user_model, "coef_")

    @pytest.mark.parametrize(
        "kwargs",
        [dict(lam=-0.1), dict(lam=1.5), dict(lam=True), dict(test_size=0.0), dict(test_size=1.0)],
    )
    def test_invalid_parameters_rejected(self, data, kwargs):
        X, y = data
        with pytest.raises(ValueError):
            FeatureSelectionProblem(X, y, **kwargs)

    def test_invalid_data_shapes_rejected(self, data):
        X, y = data
        with pytest.raises(ValueError):
            FeatureSelectionProblem(X[:, 0], y)
        with pytest.raises(ValueError):
            FeatureSelectionProblem(X, y.reshape(-1, 1))
        with pytest.raises(ValueError):
            FeatureSelectionProblem(X, y[:-1])

    def test_evaluate_rejects_wrong_type_and_length(self, problem):
        with pytest.raises(TypeError):
            problem.evaluate(RealChromosome(np.zeros(10), 0.0, 1.0))
        with pytest.raises(ValueError):
            problem.evaluate(BinaryChromosome([1, 0, 1]))
