# =============================================================================
# OWNER: P4 (4/5 Python) — Problems, Primary Study C2, Statistics & Visualization
# BRIEF LANDMARK: Part IV — Domain C, Application C2 (PRIMARY STUDY D3, p. 7)
# WHAT THIS FILE DOES: Tunes DecisionTreeClassifier hyperparameters using a
#   5-gene IntegerChromosome, 5-fold stratified CV (train only), and an
#   untouched 20% test holdout to strictly prevent data leakage.
# =============================================================================

from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.tree import DecisionTreeClassifier

from ga_framework.chromosomes.integer import IntegerChromosome
from ga_framework.problems.base import Problem


class HyperparameterOptimizationProblem(Problem):
    """Application C2: optimize DecisionTreeClassifier hyperparameters with an IntegerChromosome.

    Gene encoding (length 5):
        gene[0] -> max_depth         in [1, 20]
        gene[1] -> min_samples_split in [2, 20]
        gene[2] -> min_samples_leaf  in [1, 15]
        gene[3] -> criterion         in [0, 2]  (0='gini', 1='entropy', 2='log_loss')
        gene[4] -> max_features      in [0, 2]  (0=None, 1='sqrt', 2='log2')

    Data leakage prevention:
        A stratified test set (X_test, y_test) is held out at initialization and is
        never accessed during fitness evaluation. Evolution optimizes 5-fold (or
        cv_splits-fold) stratified cross-validation error strictly on (X_train, y_train).
    """

    CRITERIA = ("gini", "entropy", "log_loss")
    MAX_FEATURES_OPTIONS = (None, "sqrt", "log2")

    def __init__(
        self,
        X: np.ndarray,
        y: np.ndarray,
        cv_splits: int = 5,
        test_size: float = 0.2,
        random_state: int = 42,
    ):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y)

        if X.ndim != 2:
            raise ValueError("X must be a 2D array of shape (n_samples, n_features)")
        if y.ndim != 1:
            raise ValueError("y must be a 1D array")
        if len(X) != len(y):
            raise ValueError("X and y must have the same number of samples")
        if isinstance(cv_splits, bool) or not isinstance(cv_splits, int) or cv_splits < 2:
            raise ValueError("cv_splits must be an integer >= 2")
        if isinstance(test_size, bool) or not isinstance(test_size, (int, float)) or not (0.0 < test_size < 1.0):
            raise ValueError("test_size must be a float between 0.0 and 1.0")
        if isinstance(random_state, bool) or not isinstance(random_state, int):
            raise ValueError("random_state must be an integer")

        self.cv_splits = cv_splits
        self.test_size = float(test_size)
        self.random_state = random_state

        self.lower = np.array([1, 2, 1, 0, 0], dtype=np.int64)
        self.upper = np.array([20, 20, 15, 2, 2], dtype=np.int64)
        self.n_params = len(self.lower)

        # Hold out a final test split that is NEVER used during GA optimization
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X,
            y,
            test_size=self.test_size,
            random_state=self.random_state,
            stratify=y,
        )

        # Fixed folds ensure fair comparison across chromosomes and GA runs
        self.cv = StratifiedKFold(
            n_splits=self.cv_splits,
            shuffle=True,
            random_state=self.random_state,
        )

        # Cache fitness by gene bytes so identical hyperparameter sets are not re-evaluated
        self._cache: dict[bytes, float] = {}

    def _validate_chromosome(self, chromosome: IntegerChromosome) -> None:
        if not isinstance(chromosome, IntegerChromosome):
            raise TypeError("HyperparameterOptimizationProblem expects an IntegerChromosome")
        if chromosome.length != self.n_params:
            raise ValueError(
                f"Expected chromosome length {self.n_params}, got {chromosome.length}"
            )

    def decode(self, chromosome: IntegerChromosome) -> dict:
        """Convert an IntegerChromosome into DecisionTreeClassifier keyword arguments."""
        self._validate_chromosome(chromosome)
        genes = chromosome.genes
        return {
            "max_depth": int(genes[0]),
            "min_samples_split": int(genes[1]),
            "min_samples_leaf": int(genes[2]),
            "criterion": self.CRITERIA[int(genes[3])],
            "max_features": self.MAX_FEATURES_OPTIONS[int(genes[4])],
        }

    def create_random_chromosome(self, rng: np.random.Generator) -> IntegerChromosome:
        genes = np.empty(self.n_params, dtype=np.int64)
        for i in range(self.n_params):
            genes[i] = int(rng.integers(self.lower[i], self.upper[i] + 1))
        return IntegerChromosome(genes, self.lower, self.upper)

    def evaluate(self, chromosome: IntegerChromosome) -> float:
        """Return mean cross-validation classification error (1 - accuracy) to minimize."""
        self._validate_chromosome(chromosome)

        key = chromosome.genes.tobytes()
        if key in self._cache:
            return self._cache[key]

        params = self.decode(chromosome)
        model = DecisionTreeClassifier(**params, random_state=self.random_state)
        scores = cross_val_score(
            model,
            self.X_train,
            self.y_train,
            cv=self.cv,
            scoring="accuracy",
        )
        error = float(1.0 - np.mean(scores))
        self._cache[key] = error
        return error

    def evaluate_baseline(self) -> dict[str, float]:
        """Return CV and held-out test accuracy for a default DecisionTreeClassifier."""
        model = DecisionTreeClassifier(random_state=self.random_state)
        cv_scores = cross_val_score(
            model,
            self.X_train,
            self.y_train,
            cv=self.cv,
            scoring="accuracy",
        )
        model.fit(self.X_train, self.y_train)
        test_preds = model.predict(self.X_test)
        return {
            "cv_accuracy": float(np.mean(cv_scores)),
            "test_accuracy": float(accuracy_score(self.y_test, test_preds)),
        }

    def evaluate_on_test(self, chromosome: IntegerChromosome) -> dict[str, float]:
        """Evaluate a tuned chromosome on both CV (training split) and held-out test split."""
        self._validate_chromosome(chromosome)
        cv_error = self.evaluate(chromosome)
        params = self.decode(chromosome)

        model = DecisionTreeClassifier(**params, random_state=self.random_state)
        model.fit(self.X_train, self.y_train)
        test_preds = model.predict(self.X_test)
        return {
            "cv_accuracy": float(1.0 - cv_error),
            "test_accuracy": float(accuracy_score(self.y_test, test_preds)),
        }
