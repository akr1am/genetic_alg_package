from dataclasses import dataclass , field
from ga_framework.core.individual import Individual

@dataclass
class OptimizationResult:
    best_individual: Individual
    best_fitness: float
    generations_run: int
    elapsed_time: float

    # Per-generation convergence history (one value per generation)
    history_best: list[float] = field(default_factory=list)
    history_mean: list[float] = field(default_factory=list)
    history_median: list[float] = field(default_factory=list)
    history_std: list[float] = field(default_factory=list)
    history_diversity: list[float] = field(default_factory=list)
    history_pc: list[float] = field(default_factory=list)
    history_pm: list[float] = field(default_factory=list)