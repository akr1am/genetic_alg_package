# =============================================================================
# OWNER: P5 (5/5 Python) — Core GA Engine, 5 Variants, Experiments & Live Demo
# BRIEF LANDMARK: Part V — 8-Factor Experimental Protocol & Deliverable D3/D4 (p. 7-9)
# WHAT THIS FILE DOES: Orchestrates the full 15-seed study (8 factors on
#   Rosenbrock + crossover/variants on C2) and saves CSV tables + PNG figures.
# =============================================================================

"""Full Multi-Seed Experimental Suite for Deliverables D3 (C2) and D4 (Part V).

Runs:
    Part V — 8-factor sensitivity & variant study on Rosenbrock 2D (15 seeds each)
             plus comparison against scipy.optimize.minimize.
    Part IV / D3 — Application C2 (DecisionTreeClassifier Hyperparameter Optimization
             on Breast Cancer dataset, strict train/test holdout + 5-fold CV, 15 seeds).

Saves:
    - results/*.csv
    - results/experiment_summary.md
    - figures/*.png

Run from the repository root:
    python experiments/run_experiments.py
"""

from __future__ import annotations

import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize as scipy_minimize
from sklearn.datasets import load_breast_cancer

from ga_framework.core.adaptive import AdaptiveRateController
from ga_framework.core.engine import GeneticAlgorithm
from ga_framework.core.stopping import MaxCriterion
from ga_framework.operators.crossover import (
    ArithmeticCrossover,
    BLXAlphaCrossover,
    OnePointCrossover,
    SBXCrossover,
    TwoPointCrossover,
    UniformCrossover,
)
from ga_framework.operators.localSearch import (
    HillClimbingLocalSearch,
    IntegerHillClimbingLocalSearch,
)
from ga_framework.operators.mutation import GaussianMutation, RandomResettingMutation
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
from ga_framework.problems.hyperparameter_opt import HyperparameterOptimizationProblem
from ga_framework.problems.rosenbrock import RosenbrockProblem
from ga_framework.utils.statistics import (
    compare_two_configs,
    export_summary_csv,
    format_summary_table,
    run_comparison,
    summarize_comparison,
)
from ga_framework.utils.visualization import (
    plot_adaptive_rates,
    plot_boxplot,
    plot_convergence,
)
from ga_framework.variants import (
    adaptive_ga,
    elitist_ga,
    memetic_ga,
    simple_ga,
    steady_state_ga,
)

N_SEEDS = 15
SEEDS = list(range(N_SEEDS))
RESULTS_DIR = Path("results")
FIGURES_DIR = Path("figures")


def _record_experiment(
    section_title: str,
    slug: str,
    configs: dict,
    report_lines: list[str],
    ylabel: str = "Best Objective Value J(X)",
    log_scale: bool = False,
    pairwise: list[tuple[str, str]] | None = None,
) -> dict:
    print(f"\nRunning: {section_title} ({len(configs)} configs x {N_SEEDS} seeds)...")
    t0 = time.perf_counter()
    results = run_comparison(configs, seeds=SEEDS)
    elapsed = time.perf_counter() - t0
    print(f"  Completed in {elapsed:.1f} s")

    summaries = summarize_comparison(results, minimize=True)
    table = format_summary_table(summaries)
    export_summary_csv(summaries, RESULTS_DIR / f"{slug}.csv")

    fig_conv, _ = plot_convergence(
        results,
        title=f"{section_title} — Convergence (n={N_SEEDS} seeds)",
        ylabel=ylabel,
        log_scale=log_scale,
        save_path=FIGURES_DIR / f"{slug}_convergence.png",
    )
    plt.close(fig_conv)

    fig_box, _ = plot_boxplot(
        results,
        title=f"{section_title} — Final Fitness Distribution",
        ylabel=ylabel,
        log_scale=log_scale,
        save_path=FIGURES_DIR / f"{slug}_boxplot.png",
    )
    plt.close(fig_box)

    report_lines.append(f"## {section_title}")
    report_lines.append("")
    report_lines.append(table)
    report_lines.append("")

    if pairwise is not None:
        report_lines.append("Wilcoxon signed-rank tests (paired across seeds, alpha = 0.05):")
        for name_a, name_b in pairwise:
            stats = compare_two_configs(results[name_a], results[name_b], paired=True)
            sig_label = "significant" if stats["significant"] else "not significant"
            report_lines.append(
                f"- **{name_a} vs {name_b}**: statistic = {stats['statistic']:.4g}, "
                f"p = {stats['p_value']:.4g} ({sig_label})"
            )
        report_lines.append("")

    print(table)
    return results


def _run_rosenbrock_study(report_lines: list[str]) -> None:
    report_lines.append("# Part V — 8-Factor Experimental Study (Rosenbrock 2D)")
    report_lines.append("")
    report_lines.append(
        f"Baseline setup: `dim=2`, bounds `[-5, 5]`, `pop_size=40`, `generations=50`, "
        f"`Pc=0.85`, `Pm=0.10`, `Tournament(3)`, `SBX(15)`, `Gaussian(0.05)`, "
        f"`Elitist(0.05)`, `{N_SEEDS}` independent seeds."
    )
    report_lines.append("")

    problem = RosenbrockProblem(dim=2, lower=-5.0, upper=5.0)
    base_gens = 50
    base_pop = 40
    base_pc = 0.85
    base_pm = 0.10

    def make_base(
        seed: int,
        pop: int = base_pop,
        pc: float = base_pc,
        pm: float = base_pm,
        selection=None,
        crossover=None,
        replacement=None,
    ) -> GeneticAlgorithm:
        if selection is None:
            selection = TournamentSelection(3)
        if crossover is None:
            crossover = SBXCrossover(eta_c=15.0)
        if replacement is None:
            replacement = ElitistReplacement(elitism_rate=0.05)
        return GeneticAlgorithm(
            problem=problem,
            selection=selection,
            crossover=crossover,
            mutation=GaussianMutation(sigma=0.05),
            replacement=replacement,
            stopping_criterion=MaxCriterion(base_gens),
            population_size=pop,
            crossover_prob=pc,
            mutation_prob=pm,
            minimize=True,
            seed=seed,
        )

    # Factor 1: Population size
    _record_experiment(
        "Factor 1: Population Size",
        "f1_population_size",
        {
            "Pop 20": lambda s: make_base(s, pop=20),
            "Pop 40": lambda s: make_base(s, pop=40),
            "Pop 80": lambda s: make_base(s, pop=80),
        },
        report_lines,
        log_scale=True,
        pairwise=[("Pop 80", "Pop 20")],
    )

    # Factor 2: Crossover probability Pc
    _record_experiment(
        "Factor 2: Crossover Probability (Pc)",
        "f2_crossover_prob",
        {
            "Pc = 0.60": lambda s: make_base(s, pc=0.60),
            "Pc = 0.85": lambda s: make_base(s, pc=0.85),
            "Pc = 0.95": lambda s: make_base(s, pc=0.95),
        },
        report_lines,
        log_scale=True,
    )

    # Factor 3: Mutation probability Pm
    _record_experiment(
        "Factor 3: Mutation Probability (Pm)",
        "f3_mutation_prob",
        {
            "Pm = 0.01": lambda s: make_base(s, pm=0.01),
            "Pm = 0.10": lambda s: make_base(s, pm=0.10),
            "Pm = 0.30": lambda s: make_base(s, pm=0.30),
        },
        report_lines,
        log_scale=True,
    )

    # Factor 4: Selection strategy
    _record_experiment(
        "Factor 4: Selection Strategy",
        "f4_selection",
        {
            "Roulette": lambda s: make_base(s, selection=RouletteWheelSelection()),
            "SUS": lambda s: make_base(s, selection=SUSSelection()),
            "Rank": lambda s: make_base(s, selection=RankSelection()),
            "Tournament(3)": lambda s: make_base(s, selection=TournamentSelection(3)),
        },
        report_lines,
        log_scale=True,
        pairwise=[("Tournament(3)", "Roulette")],
    )

    # Factor 5: Crossover operator
    _record_experiment(
        "Factor 5: Crossover Operator (Real-Valued)",
        "f5_crossover",
        {
            "SBX": lambda s: make_base(s, crossover=SBXCrossover(eta_c=15.0)),
            "BLX-alpha": lambda s: make_base(s, crossover=BLXAlphaCrossover(alpha=0.5)),
            "Arithmetic": lambda s: make_base(s, crossover=ArithmeticCrossover()),
        },
        report_lines,
        log_scale=True,
        pairwise=[("SBX", "Arithmetic")],
    )

    # Factor 6: Replacement strategy
    _record_experiment(
        "Factor 6: Replacement Strategy",
        "f6_replacement",
        {
            "Generational": lambda s: make_base(s, replacement=GenerationalReplacement()),
            "Elitist(0.05)": lambda s: make_base(s, replacement=ElitistReplacement(0.05)),
            "SteadyState(2)": lambda s: make_base(s, replacement=SteadyStateReplacement(2)),
        },
        report_lines,
        log_scale=True,
        pairwise=[("Elitist(0.05)", "Generational")],
    )

    # Factor 7: Elitism rate
    _record_experiment(
        "Factor 7: Elitism Rate",
        "f7_elitism_rate",
        {
            "E = 0.00": lambda s: make_base(s, replacement=ElitistReplacement(0.0)),
            "E = 0.02": lambda s: make_base(s, replacement=ElitistReplacement(0.02)),
            "E = 0.05": lambda s: make_base(s, replacement=ElitistReplacement(0.05)),
            "E = 0.15": lambda s: make_base(s, replacement=ElitistReplacement(0.15)),
        },
        report_lines,
        log_scale=True,
    )

    # Factor 8: All 5 GA variants
    variant_common = dict(
        problem=problem,
        selection=TournamentSelection(3),
        crossover=SBXCrossover(eta_c=15.0),
        mutation=GaussianMutation(sigma=0.05),
        stopping_criterion=MaxCriterion(base_gens),
        population_size=base_pop,
        crossover_prob=base_pc,
        mutation_prob=base_pm,
        minimize=True,
    )
    variant_results = _record_experiment(
        "Factor 8: 5 GA Variants (Rosenbrock 2D)",
        "f8_variants_rosenbrock",
        {
            "Simple GA": lambda s: simple_ga(**variant_common, seed=s),
            "Elitist GA": lambda s: elitist_ga(**variant_common, elitism_rate=0.05, seed=s),
            "Steady-State GA": lambda s: steady_state_ga(**variant_common, num_replace=2, seed=s),
            "Adaptive GA": lambda s: adaptive_ga(
                **variant_common,
                elitism_rate=0.05,
                rate_adapter=AdaptiveRateController(min_pc=0.6, max_pc=0.95, min_pm=0.02, max_pm=0.25),
                seed=s,
            ),
            "Memetic GA": lambda s: memetic_ga(
                **variant_common,
                elitism_rate=0.05,
                local_search=HillClimbingLocalSearch(step_size=0.05, max_steps=15),
                seed=s,
            ),
        },
        report_lines,
        log_scale=True,
        pairwise=[
            ("Elitist GA", "Simple GA"),
            ("Memetic GA", "Elitist GA"),
            ("Adaptive GA", "Elitist GA"),
        ],
    )

    fig_aga, _ = plot_adaptive_rates(
        variant_results["Adaptive GA"],
        title="Adaptive GA Dynamics — Rosenbrock 2D",
        save_path=FIGURES_DIR / "f8_adaptive_dynamics_rosenbrock.png",
    )
    plt.close(fig_aga)

    # Compare against classical scipy.optimize.minimize (BFGS)
    def rosenbrock_fn(x: np.ndarray) -> float:
        return float((1.0 - x[0]) ** 2 + 100.0 * (x[1] - x[0] ** 2) ** 2)

    scipy_res = scipy_minimize(rosenbrock_fn, x0=np.array([-1.2, 1.0]), method="BFGS")
    best_memetic = min(variant_results["Memetic GA"], key=lambda r: r.best_fitness)
    report_lines.append("### Comparison vs Classical Numerical Solver (`scipy.optimize.minimize`, BFGS)")
    report_lines.append(
        f"- **BFGS**: f(x) = `{scipy_res.fun:.4e}` at `{np.round(scipy_res.x, 6).tolist()}`"
    )
    report_lines.append(
        f"- **Best Memetic GA**: f(x) = `{best_memetic.best_fitness:.4e}` "
        f"at `{np.round(best_memetic.best_individual.chromosome.genes, 6).tolist()}`"
    )
    report_lines.append("")


def _run_c2_study(report_lines: list[str]) -> None:
    report_lines.append("# Deliverable D3 — Application C2: Hyperparameter Optimization")
    report_lines.append("")
    report_lines.append(
        f"Dataset: `sklearn.datasets.load_breast_cancer` (569 samples, 30 features, binary). "
        f"Model: `DecisionTreeClassifier`. Evaluation: strict 80/20 stratified train/test holdout "
        f"+ 5-fold stratified CV on training set only. `{N_SEEDS}` independent seeds."
    )
    report_lines.append("")

    X, y = load_breast_cancer(return_X_y=True)
    problem = HyperparameterOptimizationProblem(
        X, y, cv_splits=5, test_size=0.2, random_state=42
    )
    baseline = problem.evaluate_baseline()

    report_lines.append("### Default Baseline `DecisionTreeClassifier`")
    report_lines.append(
        f"- 5-fold CV accuracy (train split): **{baseline['cv_accuracy']:.4f}** "
        f"(error = `{1.0 - baseline['cv_accuracy']:.4f}`)"
    )
    report_lines.append(
        f"- Held-out test accuracy: **{baseline['test_accuracy']:.4f}**"
    )
    report_lines.append("")

    c2_gens = 10
    c2_pop = 14

    # Crossover comparison on C2
    _record_experiment(
        "C2: Crossover Operator Comparison (IntegerChromosome)",
        "c2_crossover",
        {
            "One-Point": lambda s: elitist_ga(
                problem=problem,
                selection=TournamentSelection(3),
                crossover=OnePointCrossover(),
                mutation=RandomResettingMutation(),
                stopping_criterion=MaxCriterion(c2_gens),
                population_size=c2_pop,
                crossover_prob=0.85,
                mutation_prob=0.20,
                elitism_rate=0.10,
                minimize=True,
                seed=s,
            ),
            "Two-Point": lambda s: elitist_ga(
                problem=problem,
                selection=TournamentSelection(3),
                crossover=TwoPointCrossover(),
                mutation=RandomResettingMutation(),
                stopping_criterion=MaxCriterion(c2_gens),
                population_size=c2_pop,
                crossover_prob=0.85,
                mutation_prob=0.20,
                elitism_rate=0.10,
                minimize=True,
                seed=s,
            ),
            "Uniform": lambda s: elitist_ga(
                problem=problem,
                selection=TournamentSelection(3),
                crossover=UniformCrossover(),
                mutation=RandomResettingMutation(),
                stopping_criterion=MaxCriterion(c2_gens),
                population_size=c2_pop,
                crossover_prob=0.85,
                mutation_prob=0.20,
                elitism_rate=0.10,
                minimize=True,
                seed=s,
            ),
        },
        report_lines,
        ylabel="5-Fold CV Classification Error (1 - Accuracy)",
        log_scale=False,
        pairwise=[("Uniform", "One-Point")],
    )

    # All 5 GA variants on C2
    c2_common = dict(
        problem=problem,
        selection=TournamentSelection(3),
        crossover=UniformCrossover(),
        mutation=RandomResettingMutation(),
        stopping_criterion=MaxCriterion(c2_gens),
        population_size=c2_pop,
        crossover_prob=0.85,
        mutation_prob=0.20,
        minimize=True,
    )
    c2_variants = _record_experiment(
        "C2: 5 GA Variants (Hyperparameter Optimization)",
        "c2_variants",
        {
            "Simple GA": lambda s: simple_ga(**c2_common, seed=s),
            "Elitist GA": lambda s: elitist_ga(**c2_common, elitism_rate=0.10, seed=s),
            "Steady-State GA": lambda s: steady_state_ga(**c2_common, num_replace=2, seed=s),
            "Adaptive GA": lambda s: adaptive_ga(
                **c2_common,
                elitism_rate=0.10,
                rate_adapter=AdaptiveRateController(min_pc=0.6, max_pc=0.95, min_pm=0.05, max_pm=0.35),
                seed=s,
            ),
            "Memetic GA": lambda s: memetic_ga(
                **c2_common,
                elitism_rate=0.10,
                local_search=IntegerHillClimbingLocalSearch(max_steps=6),
                seed=s,
            ),
        },
        report_lines,
        ylabel="5-Fold CV Classification Error (1 - Accuracy)",
        log_scale=False,
        pairwise=[
            ("Elitist GA", "Simple GA"),
            ("Adaptive GA", "Elitist GA"),
            ("Memetic GA", "Elitist GA"),
        ],
    )

    fig_aga_c2, _ = plot_adaptive_rates(
        c2_variants["Adaptive GA"],
        title="Adaptive GA Dynamics — Application C2 (Hyperparameter Tuning)",
        save_path=FIGURES_DIR / "c2_adaptive_dynamics.png",
    )
    plt.close(fig_aga_c2)

    # Summarize held-out test accuracy for each variant's best run & mean across seeds
    report_lines.append("### C2 Held-Out Test Accuracy (Never Seen During Evolution)")
    report_lines.append("")
    report_lines.append("| Variant | Mean CV Acc | Best CV Acc | Mean Test Acc | Best Run Test Acc | Best Hyperparameters |")
    report_lines.append("| ------- | ----------- | ----------- | ------------- | ----------------- | -------------------- |")
    for name, res_list in c2_variants.items():
        cv_accs = []
        test_accs = []
        for r in res_list:
            metrics = problem.evaluate_on_test(r.best_individual.chromosome)
            cv_accs.append(metrics["cv_accuracy"])
            test_accs.append(metrics["test_accuracy"])
        best_idx = int(np.argmax(cv_accs))
        best_params = problem.decode(res_list[best_idx].best_individual.chromosome)
        report_lines.append(
            f"| {name} | {np.mean(cv_accs):.4f} | {cv_accs[best_idx]:.4f} | "
            f"{np.mean(test_accs):.4f} | {test_accs[best_idx]:.4f} | `{best_params}` |"
        )
    report_lines.append("")


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    total_start = time.perf_counter()
    report_lines: list[str] = [
        "# Experimental Results Summary",
        "",
        f"Generated automatically by `experiments/run_experiments.py` ({N_SEEDS} seeds per configuration).",
        "",
    ]

    _run_rosenbrock_study(report_lines)
    _run_c2_study(report_lines)

    summary_path = RESULTS_DIR / "experiment_summary.md"
    summary_path.write_text("\n".join(report_lines), encoding="utf-8")

    total_elapsed = time.perf_counter() - total_start
    print(f"\nAll experiments finished in {total_elapsed:.1f} s.")
    print(f"Saved summary report: {summary_path}")
    print(f"Saved CSV tables    : {RESULTS_DIR}/*.csv")
    print(f"Saved figures       : {FIGURES_DIR}/*.png")


if __name__ == "__main__":
    main()
