# =============================================================================
# OWNER: P5 (5/5 Python) — Core GA Engine, 5 Variants, Experiments & Live Demo
# BRIEF LANDMARK: Section 10 — Mandatory Live Multi-Problem Demo (D5, p. 9)
# WHAT THIS FILE DOES: Runs the exact same GeneticAlgorithm engine live on all
#   4 chromosome types (Real, Binary, Permutation, Integer) in one command.
# =============================================================================

"""Deliverable D5: Live Multi-Problem Demonstration.

Demonstrates that the exact same GeneticAlgorithm engine solves four distinct
optimization problems using four different chromosome representations without
modifying a single line inside the core engine.

Run from the repository root:
    python demo.py
"""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import numpy as np
from sklearn.datasets import load_breast_cancer

from ga_framework.core.engine import GeneticAlgorithm
from ga_framework.core.stopping import MaxCriterion
from ga_framework.operators.crossover import (
    OnePointCrossover,
    OrderCrossover,
    SBXCrossover,
    UniformCrossover,
)
from ga_framework.operators.mutation import (
    BitFlipMutation,
    GaussianMutation,
    RandomResettingMutation,
    SwapMutation,
)
from ga_framework.operators.replacement import ElitistReplacement
from ga_framework.operators.selection import TournamentSelection
from ga_framework.problems.feature_selection import FeatureSelectionProblem
from ga_framework.problems.hyperparameter_opt import HyperparameterOptimizationProblem
from ga_framework.problems.rosenbrock import RosenbrockProblem
from ga_framework.problems.tsp import TSPProblem
from ga_framework.utils.visualization import plot_tsp_tour


def _print_header(number: int, title: str, representation: str, operators: str) -> None:
    print()
    print("=" * 72)
    print(f"[{number}] {title}")
    print(f"    Chromosome: {representation}")
    print(f"    Operators:  {operators}")
    print("=" * 72)


def main() -> None:
    print("Live Multi-Problem Demo — Single Generic GeneticAlgorithm Engine")
    X, y = load_breast_cancer(return_X_y=True)

    # 1. Continuous Optimization: Rosenbrock (RealChromosome)
    _print_header(
        1,
        "Rosenbrock Function (2D)",
        "RealChromosome",
        "Tournament(3) + SBX(15) + Gaussian(0.05) + Elitist(0.05)",
    )
    ros_problem = RosenbrockProblem(dim=2, lower=-5.0, upper=5.0)
    ros_engine = GeneticAlgorithm(
        problem=ros_problem,
        selection=TournamentSelection(3),
        crossover=SBXCrossover(eta_c=15.0),
        mutation=GaussianMutation(sigma=0.05),
        replacement=ElitistReplacement(elitism_rate=0.05),
        stopping_criterion=MaxCriterion(100),
        population_size=80,
        crossover_prob=0.85,
        mutation_prob=0.15,
        minimize=True,
        seed=42,
    )
    ros_res = ros_engine.run()
    print(f"  Gen 0 best fitness : {ros_res.history_best[0]:.6f}")
    print(f"  Final best fitness : {ros_res.best_fitness:.6f}  (global minimum = 0.0 at [1, 1])")
    print(f"  Best solution (x,y): {np.round(ros_res.best_individual.chromosome.genes, 5)}")
    print(f"  Time               : {ros_res.elapsed_time:.3f} s")

    # 2. Machine Learning: Feature Selection (BinaryChromosome)
    _print_header(
        2,
        "Breast Cancer Feature Selection (Application C1)",
        "BinaryChromosome",
        "Tournament(3) + One-Point + Bit-Flip + Elitist(0.05)",
    )
    fs_problem = FeatureSelectionProblem(X, y, lam=0.05, test_size=0.2, random_state=42)
    fs_baseline = fs_problem.evaluate_baseline()
    fs_engine = GeneticAlgorithm(
        problem=fs_problem,
        selection=TournamentSelection(3),
        crossover=OnePointCrossover(),
        mutation=BitFlipMutation(),
        replacement=ElitistReplacement(elitism_rate=0.05),
        stopping_criterion=MaxCriterion(20),
        population_size=30,
        crossover_prob=0.85,
        mutation_prob=1.0 / X.shape[1],
        minimize=True,
        seed=42,
    )
    fs_res = fs_engine.run()
    fs_chrom = fs_res.best_individual.chromosome
    selected = int(np.sum(fs_chrom.genes))
    fs_acc = fs_problem.accuracy_of(fs_chrom)
    print(f"  Baseline (all {X.shape[1]} features) accuracy : {fs_baseline:.4f}")
    print(f"  Gen 0 best objective            : {fs_res.history_best[0]:.6f}")
    print(f"  Final best objective            : {fs_res.best_fitness:.6f}")
    print(f"  Selected features               : {selected} / {X.shape[1]} ({100.0 * (1.0 - selected / X.shape[1]):.1f}% reduction)")
    print(f"  GA validation accuracy          : {fs_acc:.4f}")
    print(f"  Time                            : {fs_res.elapsed_time:.3f} s")

    # 3. Combinatorial Optimization: Traveling Salesman Problem (PermutationChromosome)
    _print_header(
        3,
        "Traveling Salesman Problem (20 cities, Application D2)",
        "PermutationChromosome",
        "Tournament(3) + Order Crossover (OX) + Swap + Elitist(0.05)",
    )
    coords = np.random.default_rng(42).uniform(0.0, 100.0, size=(20, 2))
    tsp_problem = TSPProblem.from_coordinates(coords)
    tsp_engine = GeneticAlgorithm(
        problem=tsp_problem,
        selection=TournamentSelection(3),
        crossover=OrderCrossover(),
        mutation=SwapMutation(),
        replacement=ElitistReplacement(elitism_rate=0.05),
        stopping_criterion=MaxCriterion(200),
        population_size=100,
        crossover_prob=0.85,
        mutation_prob=0.25,
        minimize=True,
        seed=42,
    )
    tsp_res = tsp_engine.run()
    print(f"  Gen 0 best tour length : {tsp_res.history_best[0]:.2f}")
    print(f"  Final best tour length : {tsp_res.best_fitness:.2f}")
    print(f"  Best tour              : {tsp_res.best_individual.chromosome.genes.tolist()}")
    print(f"  Time                   : {tsp_res.elapsed_time:.3f} s")
    plot_tsp_tour(
        coords,
        tsp_res.best_individual.chromosome,
        title=f"Demo TSP Best Tour (length = {tsp_res.best_fitness:.2f})",
        save_path="figures/demo_tsp_tour.png",
    )
    print("  Saved tour plot        : figures/demo_tsp_tour.png")

    # 4. Machine Learning: Hyperparameter Optimization (IntegerChromosome — Primary Study C2)
    _print_header(
        4,
        "Decision Tree Hyperparameter Optimization (Application C2)",
        "IntegerChromosome",
        "Tournament(3) + Uniform + Random Resetting + Elitist(0.10)",
    )
    hp_problem = HyperparameterOptimizationProblem(
        X, y, cv_splits=5, test_size=0.2, random_state=42
    )
    hp_baseline = hp_problem.evaluate_baseline()
    hp_engine = GeneticAlgorithm(
        problem=hp_problem,
        selection=TournamentSelection(3),
        crossover=UniformCrossover(),
        mutation=RandomResettingMutation(),
        replacement=ElitistReplacement(elitism_rate=0.10),
        stopping_criterion=MaxCriterion(15),
        population_size=24,
        crossover_prob=0.85,
        mutation_prob=0.20,
        minimize=True,
        seed=42,
    )
    hp_res = hp_engine.run()
    hp_chrom = hp_res.best_individual.chromosome
    hp_metrics = hp_problem.evaluate_on_test(hp_chrom)
    print(f"  Baseline default DT  — CV acc: {hp_baseline['cv_accuracy']:.4f} | Test acc: {hp_baseline['test_accuracy']:.4f}")
    print(f"  Gen 0 best CV error  : {hp_res.history_best[0]:.4f}")
    print(f"  Final best CV error  : {hp_res.best_fitness:.4f}")
    print(f"  GA-tuned DT          — CV acc: {hp_metrics['cv_accuracy']:.4f} | Test acc: {hp_metrics['test_accuracy']:.4f}")
    print(f"  Best hyperparameters : {hp_problem.decode(hp_chrom)}")
    print(f"  Time                 : {hp_res.elapsed_time:.3f} s")

    print()
    print("=" * 72)
    print("Done! All 4 problems were solved by the exact same GeneticAlgorithm class.")
    print("=" * 72)


if __name__ == "__main__":
    main()
