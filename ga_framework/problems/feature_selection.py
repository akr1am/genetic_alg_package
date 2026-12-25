# =============================================================================
# OWNER: P4 (4/5 Python) — Problems, Primary Study C2, Statistics & Visualization
# BRIEF LANDMARK: Part IV — Domain C, Application C1 (Feature Selection, p. 7)
# WHAT THIS FILE DOES: Uses a BinaryChromosome mask to select informative ML
#   features, minimizing J(X) = classification_error + lam * (selected / total).
# =============================================================================

import numpy as np
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from ga_framework.chromosomes.binary import BinaryChromosome
from ga_framework.problems.base import Problem


class FeatureSelectionProblem(Problem):
    def __init__(
        self,
        X: np.ndarray,
        y: np.ndarray,
        lam: float = 0.05,
        test_size: float = 0.2,
        random_state: int = 42,
        model=None,
    ):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y)

        if X.ndim != 2:
            raise ValueError("X must be a 2D array of shape (n_samples, n_features)")
        if y.ndim != 1:
            raise ValueError("y must be a 1D array")
        if len(X) != len(y):
            raise ValueError("X and y must have the same number of samples")
        if isinstance(lam, bool) or not isinstance(lam, (int, float)) or not (0.0 <= lam <= 1.0):
            raise ValueError("lam must be a float between 0.0 and 1.0")
        if isinstance(test_size, bool) or not isinstance(test_size, (int, float)) or not (0.0 < test_size < 1.0):
            raise ValueError("test_size must be between 0.0 and 1.0")

        self.n_features = X.shape[1]
        self.lam = float(lam)
        # clone() so we never mutate a model object owned by the caller
        self.model = clone(model) if model is not None else LogisticRegression(max_iter=500)

        X_train, X_val, self.y_train, self.y_val = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )

        # Scale once using training stats only (prevents data leakage and speeds up convergence)
        scaler = StandardScaler()
        self.X_train = scaler.fit_transform(X_train)
        self.X_val = scaler.transform(X_val)

        # Cache fitness by bitmask bytes to avoid re-training on identical subsets
        self._cache: dict[bytes, float] = {}

    def create_random_chromosome(self, rng: np.random.Generator) -> BinaryChromosome:
        genes = rng.integers(0, 2, size=self.n_features)
        if not np.any(genes):
            genes[rng.integers(0, self.n_features)] = 1
        return BinaryChromosome(genes)

    def evaluate(self, chromosome: BinaryChromosome) -> float:
        if not isinstance(chromosome, BinaryChromosome):
            raise TypeError("FeatureSelectionProblem expects a BinaryChromosome")
        if chromosome.length != self.n_features:
            raise ValueError(f"Expected chromosome length {self.n_features}, got {chromosome.length}")

        key = chromosome.genes.tobytes()
        if key in self._cache:
            return self._cache[key]

        mask = chromosome.genes.astype(bool)
        num_selected = int(np.sum(mask))

        # Penalty when zero features are selected (infeasible empty subset, Q4.2/Q4.3).
        if num_selected == 0:
            score = 1.0 + self.lam
        else:
            self.model.fit(self.X_train[:, mask], self.y_train)
            preds = self.model.predict(self.X_val[:, mask])
            error_rate = 1.0 - accuracy_score(self.y_val, preds)
            feature_ratio = num_selected / self.n_features
            # Static penalty formula: balance prediction error against subset size.
            score = float(error_rate + self.lam * feature_ratio)

        self._cache[key] = score
        return score

    def accuracy_of(self, chromosome: BinaryChromosome) -> float:
        """Validation accuracy of the subset encoded by `chromosome` (for comparison with the baseline)."""
        if not isinstance(chromosome, BinaryChromosome):
            raise TypeError("FeatureSelectionProblem expects a BinaryChromosome")
        if chromosome.length != self.n_features:
            raise ValueError(f"Expected chromosome length {self.n_features}, got {chromosome.length}")
        mask = chromosome.genes.astype(bool)
        if not np.any(mask):
            return 0.0
        self.model.fit(self.X_train[:, mask], self.y_train)
        return float(accuracy_score(self.y_val, self.model.predict(self.X_val[:, mask])))

    def evaluate_baseline(self) -> float:
        """Return validation accuracy using all features (for Deliverable D3 comparison)."""
        self.model.fit(self.X_train, self.y_train)
        preds = self.model.predict(self.X_val)
        return float(accuracy_score(self.y_val, preds))