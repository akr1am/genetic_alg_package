# =============================================================================
# OWNER: P4 (4/5 Python) — Problems, Primary Study C2, Statistics & Visualization
# BRIEF LANDMARK: Part V — Experimental Evaluation Protocol & Deliverable D4 (p. 8-9)
# WHAT THIS FILE DOES: Runs multi-seed GA comparisons (15-30 seeds), computes
#   Best/Mean/Median/Std/Time, aligns histories across early-stopped runs,
#   performs Wilcoxon / Mann-Whitney U tests, and exports Markdown/CSV tables.
# =============================================================================

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Mapping, Sequence

import numpy as np
from scipy.stats import mannwhitneyu, wilcoxon

from ga_framework.core.engine import GeneticAlgorithm
from ga_framework.core.result import OptimizationResult


@dataclass
class ExperimentSummary:
    name: str
    n_runs: int
    best_fitness: float
    worst_fitness: float
    mean_fitness: float
    median_fitness: float
    std_fitness: float
    mean_generations: float
    std_generations: float
    mean_time: float
    std_time: float


def run_multi_seed(
    ga_factory: Callable[[int], GeneticAlgorithm],
    seeds: Iterable[int] = range(30),
) -> list[OptimizationResult]:
    """Run one GA configuration over multiple independent random seeds."""
    seed_list = list(seeds)
    if len(seed_list) == 0:
        raise ValueError("seeds must contain at least one seed")

    results = []
    for seed in seed_list:
        ga = ga_factory(int(seed))
        result = ga.run()
        results.append(result)

    return results


def run_comparison(
        
    configs: Mapping[str, Callable[[int], GeneticAlgorithm]],
    seeds: Iterable[int] = range(30),
) -> dict[str, list[OptimizationResult]]:
    
    """Run multiple named GA configurations using the same list of seeds."""

    seed_list = list(seeds)
    if len(configs) == 0:
        raise ValueError("configs must contain at least one configuration")

    all_results = {}
    for name, factory in configs.items():
        all_results[name] = run_multi_seed(factory, seed_list)

    return all_results


def summarize_results(
    name: str,
    results: Sequence[OptimizationResult],
    minimize: bool = True,
) -> ExperimentSummary:
    """Compute summary statistics across multi-seed runs."""
    if len(results) == 0:
        raise ValueError("results cannot be empty")

    fitnesses = []
    generations = []
    times = []

    for r in results:
        fitnesses.append(r.best_fitness)
        generations.append(r.generations_run)
        times.append(r.elapsed_time)

    fitness_arr = np.array(fitnesses, dtype=np.float64)
    gen_arr = np.array(generations, dtype=np.float64)
    time_arr = np.array(times, dtype=np.float64)

    if minimize:
        best = float(np.min(fitness_arr))
        worst = float(np.max(fitness_arr))
    else:
        best = float(np.max(fitness_arr))
        worst = float(np.min(fitness_arr))

    if len(results) > 1:
        std_fitness = float(np.std(fitness_arr, ddof=1))
        std_generations = float(np.std(gen_arr, ddof=1))
        std_time = float(np.std(time_arr, ddof=1))
    else:
        std_fitness = 0.0
        std_generations = 0.0
        std_time = 0.0

    return ExperimentSummary(
        name=name,
        n_runs=len(results),
        best_fitness=best,
        worst_fitness=worst,
        mean_fitness=float(np.mean(fitness_arr)),
        median_fitness=float(np.median(fitness_arr)),
        std_fitness=std_fitness,
        mean_generations=float(np.mean(gen_arr)),
        std_generations=std_generations,
        mean_time=float(np.mean(time_arr)),
        std_time=std_time,
    )


def summarize_comparison(
    results_by_config: Mapping[str, Sequence[OptimizationResult]],
    minimize: bool = True,
) -> list[ExperimentSummary]:
    """Summarize every configuration in a comparison dictionary."""
    summaries = []
    for name, results in results_by_config.items():
        summary = summarize_results(name, results, minimize=minimize)
        summaries.append(summary)
    return summaries


def align_histories(
    results: Sequence[OptimizationResult],
    attr: str = "history_best",
) -> np.ndarray:
    """Stack per-generation histories into a 2D array of shape (n_runs, max_len).

    If early stopping made some runs shorter than others, pad the end of
    shorter runs with their last recorded value so curves stay aligned.
    """
    if len(results) == 0:
        raise ValueError("results cannot be empty")

    histories = []
    max_len = 0
    for r in results:
        history = getattr(r, attr)
        if len(history) == 0:
            raise ValueError(f"Some results have an empty '{attr}' history")
        histories.append(history)
        if len(history) > max_len:
            max_len = len(history)

    matrix = np.empty((len(histories), max_len), dtype=np.float64)
    for i, history in enumerate(histories):
        arr = np.array(history, dtype=np.float64)
        length = len(arr)
        matrix[i, :length] = arr
        if length < max_len:
            matrix[i, length:] = arr[-1]

    return matrix


def compare_two_configs(
    results_a: Sequence[OptimizationResult],
    results_b: Sequence[OptimizationResult],
    paired: bool = True,
    alpha: float = 0.05,
) -> dict[str, float | bool | str]:
    """Run a statistical test (Wilcoxon or Mann-Whitney U) between two configs."""
    if len(results_a) == 0 or len(results_b) == 0:
        raise ValueError("Both result lists must be non-empty")

    scores_a = np.array([r.best_fitness for r in results_a], dtype=np.float64)
    scores_b = np.array([r.best_fitness for r in results_b], dtype=np.float64)

    if paired and len(scores_a) == len(scores_b):
        diffs = scores_a - scores_b
        if np.allclose(diffs, 0.0):
            return {
                "test": "wilcoxon",
                "statistic": 0.0,
                "p_value": 1.0,
                "significant": False,
            }
        stat, p_value = wilcoxon(scores_a, scores_b)
        test_name = "wilcoxon"
    else:
        stat, p_value = mannwhitneyu(scores_a, scores_b, alternative="two-sided")
        test_name = "mannwhitneyu"

    return {
        "test": test_name,
        "statistic": float(stat),
        "p_value": float(p_value),
        "significant": bool(p_value < alpha),
    }


def format_summary_table(summaries: Sequence[ExperimentSummary]) -> str:
    """Build a readable Markdown table from a list of ExperimentSummary objects."""
    headers = [
        "Configuration",
        "Runs",
        "Best",
        "Mean ± Std",
        "Median",
        "Gens (Mean ± Std)",
        "Time s (Mean ± Std)",
    ]

    rows = []
    for s in summaries:
        row = [
            s.name,
            str(s.n_runs),
            f"{s.best_fitness:.4g}",
            f"{s.mean_fitness:.4g} ± {s.std_fitness:.3g}",
            f"{s.median_fitness:.4g}",
            f"{s.mean_generations:.1f} ± {s.std_generations:.1f}",
            f"{s.mean_time:.3f} ± {s.std_time:.3f}",
        ]
        rows.append(row)

    # Find the widest string in each column so columns align nicely
    widths = []
    for col in range(len(headers)):
        col_width = len(headers[col])
        for row in rows:
            if len(row[col]) > col_width:
                col_width = len(row[col])
        widths.append(col_width)

    lines = []

    header_cells = []
    sep_cells = []
    for col in range(len(headers)):
        header_cells.append(headers[col].ljust(widths[col]))
        sep_cells.append("-" * widths[col])

    lines.append("| " + " | ".join(header_cells) + " |")
    lines.append("| " + " | ".join(sep_cells) + " |")

    for row in rows:
        row_cells = []
        for col in range(len(headers)):
            row_cells.append(row[col].ljust(widths[col]))
        lines.append("| " + " | ".join(row_cells) + " |")

    return "\n".join(lines)


def export_summary_csv(
    summaries: Sequence[ExperimentSummary],
    path: str | Path,
) -> Path:
    """Write summary statistics to a CSV file."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "name",
        "n_runs",
        "best_fitness",
        "worst_fitness",
        "mean_fitness",
        "median_fitness",
        "std_fitness",
        "mean_generations",
        "std_generations",
        "mean_time",
        "std_time",
    ]

    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for s in summaries:
            writer.writerow(
                {
                    "name": s.name,
                    "n_runs": s.n_runs,
                    "best_fitness": s.best_fitness,
                    "worst_fitness": s.worst_fitness,
                    "mean_fitness": s.mean_fitness,
                    "median_fitness": s.median_fitness,
                    "std_fitness": s.std_fitness,
                    "mean_generations": s.mean_generations,
                    "std_generations": s.std_generations,
                    "mean_time": s.mean_time,
                    "std_time": s.std_time,
                }
            )

    return out_path
