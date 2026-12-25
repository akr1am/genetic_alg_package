"""Tests for utils/statistics.py, utils/visualization.py, and variants.py."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

from ga_framework.chromosomes.permutation import PermutationChromosome
from ga_framework.core.stopping import MaxCriterion, StagnationCriterion
from ga_framework.operators.crossover import SBXCrossover
from ga_framework.operators.localSearch import HillClimbingLocalSearch
from ga_framework.operators.mutation import GaussianMutation
from ga_framework.operators.selection import TournamentSelection
from ga_framework.problems.rosenbrock import RosenbrockProblem
from ga_framework.utils import (
    align_histories,
    compare_two_configs,
    export_summary_csv,
    format_summary_table,
    plot_adaptive_rates,
    plot_boxplot,
    plot_convergence,
    plot_tsp_tour,
    run_comparison,
    summarize_comparison,
)
from ga_framework.variants import (
    adaptive_ga,
    elitist_ga,
    memetic_ga,
    simple_ga,
    steady_state_ga,
)


def _sample_configs():
    problem = RosenbrockProblem(dim=2)
    base = dict(
        problem=problem,
        selection=TournamentSelection(3),
        crossover=SBXCrossover(15.0),
        mutation=GaussianMutation(0.05),
        population_size=16,
    )
    return {
        "Simple": lambda s: simple_ga(**base, stopping_criterion=MaxCriterion(10), seed=s),
        "Elitist": lambda s: elitist_ga(**base, stopping_criterion=MaxCriterion(10), seed=s),
        "Steady-State": lambda s: steady_state_ga(**base, stopping_criterion=MaxCriterion(10), seed=s),
        "Adaptive": lambda s: adaptive_ga(**base, stopping_criterion=MaxCriterion(10), seed=s),
        "Memetic": lambda s: memetic_ga(
            **base,
            stopping_criterion=MaxCriterion(10),
            local_search=HillClimbingLocalSearch(step_size=0.05, max_steps=5),
            seed=s,
        ),
    }


class TestVariantsAndStatistics:
    def test_all_five_variants_run_and_summarize(self, tmp_path):
        results = run_comparison(_sample_configs(), seeds=range(4))
        assert set(results.keys()) == {"Simple", "Elitist", "Steady-State", "Adaptive", "Memetic"}
        assert all(len(v) == 4 for v in results.values())

        summaries = summarize_comparison(results, minimize=True)
        assert len(summaries) == 5
        for s in summaries:
            assert s.n_runs == 4
            assert s.best_fitness <= s.mean_fitness <= s.worst_fitness + 1e-12
            assert s.std_fitness >= 0.0
            assert s.mean_generations == pytest.approx(10.0)
            assert s.mean_time > 0.0

        table = format_summary_table(summaries)
        assert "Configuration" in table
        assert "Memetic" in table

        csv_path = export_summary_csv(summaries, tmp_path / "summary.csv")
        assert csv_path.exists()
        assert "Memetic" in csv_path.read_text(encoding="utf-8")

    def test_align_histories_handles_early_stopping(self):
        problem = RosenbrockProblem(dim=2)
        results = [
            elitist_ga(
                problem=problem,
                selection=TournamentSelection(3),
                crossover=SBXCrossover(),
                mutation=GaussianMutation(),
                stopping_criterion=StagnationCriterion(patience=3, max_generations=15),
                population_size=12,
                seed=s,
            ).run()
            for s in range(4)
        ]
        mat = align_histories(results, attr="history_best")
        assert mat.shape[0] == 4
        assert mat.shape[1] == max(len(r.history_best) for r in results)
        for i, r in enumerate(results):
            assert mat[i, -1] == pytest.approx(r.history_best[-1])

    def test_compare_two_configs_wilcoxon_and_mannwhitney(self):
        configs = _sample_configs()
        res = run_comparison({"Elitist": configs["Elitist"], "Simple": configs["Simple"]}, seeds=range(6))

        paired = compare_two_configs(res["Elitist"], res["Simple"], paired=True)
        assert paired["test"] == "wilcoxon"
        assert 0.0 <= paired["p_value"] <= 1.0
        assert isinstance(paired["significant"], bool)

        identical = compare_two_configs(res["Elitist"], res["Elitist"], paired=True)
        assert identical["p_value"] == 1.0
        assert identical["significant"] is False

        unpaired = compare_two_configs(res["Elitist"], res["Simple"], paired=False)
        assert unpaired["test"] == "mannwhitneyu"
        assert 0.0 <= unpaired["p_value"] <= 1.0


class TestVisualization:
    def test_all_plots_render_and_save(self, tmp_path):
        configs = _sample_configs()
        res = run_comparison(
            {"Elitist": configs["Elitist"], "Adaptive": configs["Adaptive"]},
            seeds=range(3),
        )

        p1 = tmp_path / "convergence.png"
        fig1, _ = plot_convergence(res, log_scale=True, save_path=p1)
        assert p1.exists() and p1.stat().st_size > 0
        plt.close(fig1)

        p2 = tmp_path / "boxplot.png"
        fig2, _ = plot_boxplot(res, save_path=p2)
        assert p2.exists() and p2.stat().st_size > 0
        plt.close(fig2)

        p3 = tmp_path / "adaptive.png"
        fig3, _ = plot_adaptive_rates(res["Adaptive"], save_path=p3)
        assert p3.exists() and p3.stat().st_size > 0
        plt.close(fig3)

        p4 = tmp_path / "tsp.png"
        coords = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=float)
        fig4, _ = plot_tsp_tour(coords, PermutationChromosome([0, 1, 2, 3]), save_path=p4)
        assert p4.exists() and p4.stat().st_size > 0
        plt.close(fig4)
