# =============================================================================
# OWNER: P4 (4/5 Python) — Problems, Primary Study C2, Statistics & Visualization
# BRIEF LANDMARK: Part V — Figure 5, Figure 6 & Deliverable D4 Visuals (p. 7-9)
# WHAT THIS FILE DOES: Generates 300 DPI matplotlib figures: convergence curves
#   with ±1 std bands, final fitness boxplots, adaptive Pc/Pm dynamics, and 2D TSP tours.
# =============================================================================

from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np

from ga_framework.chromosomes.permutation import PermutationChromosome
from ga_framework.core.result import OptimizationResult
from ga_framework.utils.statistics import align_histories


def _save_or_show(
    fig: plt.Figure,
    save_path: str | Path | None = None,
    show: bool = False,
    dpi: int = 300,
) -> None:
    fig.tight_layout()
    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=dpi, bbox_inches="tight")
    if show:
        plt.show()


def plot_convergence(
    results_by_config: Mapping[str, Sequence[OptimizationResult]],
    title: str = "Multi-Seed Convergence Analysis",
    ylabel: str = "Objective Value J(X)",
    log_scale: bool = False,
    save_path: str | Path | None = None,
    show: bool = False,
) -> tuple[plt.Figure, plt.Axes]:
    """Plot mean convergence curves with shaded ±1 standard deviation bands."""
    if len(results_by_config) == 0:
        raise ValueError("results_by_config cannot be empty")

    fig, ax = plt.subplots(figsize=(9, 5))
    linestyles = ["-", "--", "-.", ":"]

    index = 0
    for name, results in results_by_config.items():
        matrix = align_histories(results, attr="history_best")
        generations = np.arange(matrix.shape[1])
        mean = np.mean(matrix, axis=0)

        if matrix.shape[0] > 1:
            std = np.std(matrix, axis=0, ddof=1)
        else:
            std = np.zeros_like(mean)

        lower = mean - std
        upper = mean + std
        if log_scale:
            lower = np.maximum(lower, 1e-12)

        style = linestyles[index % len(linestyles)]
        lines = ax.plot(
            generations,
            mean,
            linestyle=style,
            linewidth=2.0,
            label=f"{name} (Mean, n={len(results)})",
        )
        color = lines[0].get_color()

        ax.fill_between(
            generations,
            lower,
            upper,
            color=color,
            alpha=0.18,
            label=f"{name} (±1 std)",
        )
        index += 1

    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_xlabel("Generation", fontsize=11)
    ax.set_ylabel(ylabel, fontsize=11)
    if log_scale:
        ax.set_yscale("log")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(fontsize=9, frameon=True)

    _save_or_show(fig, save_path=save_path, show=show)
    return fig, ax


def plot_boxplot(
    results_by_config: Mapping[str, Sequence[OptimizationResult]],
    title: str = "Final Best Fitness Comparison",
    ylabel: str = "Best Fitness",
    log_scale: bool = False,
    save_path: str | Path | None = None,
    show: bool = False,
) -> tuple[plt.Figure, plt.Axes]:
    """Plot side-by-side boxplots of final best fitness across seeds."""
    if len(results_by_config) == 0:
        raise ValueError("results_by_config cannot be empty")

    labels = []
    data = []
    for name, results in results_by_config.items():
        labels.append(name)
        fitness_values = []
        for r in results:
            fitness_values.append(r.best_fitness)
        data.append(fitness_values)

    width = max(7, 1.6 * len(labels))
    fig, ax = plt.subplots(figsize=(width, 5))

    bp = ax.boxplot(
        data,
        tick_labels=labels,
        patch_artist=True,
        showmeans=True,
        meanprops={
            "marker": "D",
            "markerfacecolor": "white",
            "markeredgecolor": "black",
            "markersize": 6,
        },
        medianprops={"color": "black", "linewidth": 1.8},
    )

    cmap = plt.get_cmap("tab10")
    for i, patch in enumerate(bp["boxes"]):
        patch.set_facecolor(cmap(i % 10))
        patch.set_alpha(0.65)

    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_ylabel(ylabel, fontsize=11)
    if log_scale:
        ax.set_yscale("log")
    if len(labels) > 4:
        ax.tick_params(axis="x", rotation=20)
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)

    _save_or_show(fig, save_path=save_path, show=show)
    return fig, ax


def plot_adaptive_rates(
    results: OptimizationResult | Sequence[OptimizationResult],
    title: str = "Adaptive GA (AGA) Dynamics",
    save_path: str | Path | None = None,
    show: bool = False,
) -> tuple[plt.Figure, plt.Axes]:
    """Plot normalized population diversity alongside adaptive Pc and Pm."""
    if isinstance(results, OptimizationResult):
        res_list = [results]
    else:
        res_list = list(results)

    if len(res_list) == 0:
        raise ValueError("results cannot be empty")

    std_mat = align_histories(res_list, attr="history_std")
    pc_mat = align_histories(res_list, attr="history_pc")
    pm_mat = align_histories(res_list, attr="history_pm")

    mean_std = np.mean(std_mat, axis=0)
    initial_std = max(float(mean_std[0]), 1e-12)
    norm_std = mean_std / initial_std

    mean_pc = np.mean(pc_mat, axis=0)
    mean_pm = np.mean(pm_mat, axis=0)
    generations = np.arange(len(mean_std))

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(generations, norm_std, linewidth=2.0, label="Population Diversity (Norm. Fitness Std)")
    ax.plot(generations, mean_pc, linestyle="-.", linewidth=2.0, label="Adaptive Pc")
    ax.plot(generations, mean_pm, linestyle="--", linewidth=2.0, label="Adaptive Pm")

    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_xlabel("Generation", fontsize=11)
    ax.set_ylabel("Normalized Value / Probability", fontsize=11)
    ax.set_ylim(-0.02, 1.08)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(fontsize=9, frameon=True)

    _save_or_show(fig, save_path=save_path, show=show)
    return fig, ax


def plot_tsp_tour(
    coordinates: np.ndarray,
    chromosome: PermutationChromosome,
    title: str = "Best TSP Tour",
    save_path: str | Path | None = None,
    show: bool = False,
) -> tuple[plt.Figure, plt.Axes]:
    """Draw a 2D TSP tour from city coordinates and a PermutationChromosome."""
    coords = np.asarray(coordinates, dtype=np.float64)
    if coords.ndim != 2 or coords.shape[1] != 2:
        raise ValueError("coordinates must have shape (n_cities, 2)")
    if not isinstance(chromosome, PermutationChromosome):
        raise TypeError("chromosome must be a PermutationChromosome")

    tour = chromosome.genes
    # Append the starting city at the end so the plotted loop closes
    closed_tour = np.append(tour, tour[0])
    ordered = coords[closed_tour]

    fig, ax = plt.subplots(figsize=(6.5, 6))
    ax.plot(ordered[:, 0], ordered[:, 1], "-o", linewidth=1.8, markersize=6)
    ax.scatter(ordered[0, 0], ordered[0, 1], color="red", s=90, zorder=5, label="Start")

    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_xlabel("X", fontsize=11)
    ax.set_ylabel("Y", fontsize=11)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(fontsize=9)

    _save_or_show(fig, save_path=save_path, show=show)
    return fig, ax
