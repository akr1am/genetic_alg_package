# =============================================================================
# OWNER: P5 (5/5 Python) — Core GA Engine, 5 Variants, Experiments & Live Demo
# BRIEF LANDMARK: Part II — Task 4 Generic GeneticAlgorithm & 10-Step Pipeline (p. 5-6)
# WHAT THIS FILE DOES: Coordinates the entire evolutionary loop with ZERO
#   problem-specific code. Every component is injected via Dependency Injection.
# =============================================================================

import time
import numpy as np
from ga_framework.core.adaptive import AdaptiveRateController
from ga_framework.operators.localSearch import LocalSearchOperator
from ga_framework.core.individual import Individual
from ga_framework.core.population import Population
from ga_framework.core.result import OptimizationResult
from ga_framework.core.stopping import StoppingCriterion
from ga_framework.problems.base import Problem
from ga_framework.operators.base import (
    CrossoverOperator,
    MutationOperator,
    ReplacementStrategy,
    SelectionOperator,
)


class GeneticAlgorithm:

    def __init__(
        self,
        problem: Problem,
        selection: SelectionOperator,
        crossover: CrossoverOperator,
        mutation: MutationOperator,
        replacement: ReplacementStrategy,
        stopping_criterion: StoppingCriterion,
        population_size: int = 120,
        crossover_prob: float = 0.85,
        mutation_prob: float = 0.05,
        minimize: bool = True,
        seed: int | None = None,
        rate_adapter: AdaptiveRateController | None = None,
        local_search: LocalSearchOperator | None = None,
    ):
        
        # Dependency Injection (Figure 1, p. 1): validate and store all pluggable strategies.
        if not isinstance(problem, Problem):
            raise TypeError("problem must be an instance of Problem")
        if not isinstance(selection, SelectionOperator):
            raise TypeError("selection must be an instance of SelectionOperator")
        if not isinstance(crossover, CrossoverOperator):
            raise TypeError("crossover must be an instance of CrossoverOperator")
        if not isinstance(mutation, MutationOperator):
            raise TypeError("mutation must be an instance of MutationOperator")
        if not isinstance(replacement, ReplacementStrategy):
            raise TypeError("replacement must be an instance of ReplacementStrategy")
        if not isinstance(stopping_criterion, StoppingCriterion):
            raise TypeError("stopping_criterion must be an instance of StoppingCriterion")

        if isinstance(population_size, bool) or not isinstance(population_size, int):
            raise TypeError("population_size must be an integer")
        if population_size < 2:
            raise ValueError("population_size must be at least 2")

        for name, prob in (("crossover_prob", crossover_prob), ("mutation_prob", mutation_prob)):
            if isinstance(prob, bool) or not isinstance(prob, (int, float)):
                raise TypeError(f"{name} must be a number")
            if not (0.0 <= prob <= 1.0):
                raise ValueError(f"{name} must be between 0.0 and 1.0")

        if not isinstance(minimize, bool):
            raise TypeError("minimize must be a boolean")

        if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
            raise TypeError("seed must be an integer or None")
        if rate_adapter is not None and not isinstance(rate_adapter, AdaptiveRateController):
            raise TypeError("rate_adapter must be an instance of AdaptiveRateController or None")
        if local_search is not None and not isinstance(local_search, LocalSearchOperator):
            raise TypeError("local_search must be an instance of LocalSearchOperator or None")

  
        self.problem = problem
        self.selection = selection
        self.crossover = crossover
        self.mutation = mutation
        self.replacement = replacement
        self.stopping_criterion = stopping_criterion
        self.population_size = population_size
        self.crossover_prob = float(crossover_prob)
        self.mutation_prob = float(mutation_prob)
        self.minimize = minimize
        self.seed = seed
        self.rate_adapter = rate_adapter
        self.local_search = local_search

    def _initialize_population(self, rng:np.random.Generator) -> Population :
        individuals = [Individual(self.problem.create_random_chromosome(rng)) for _ in range(self.population_size)]
        return Population(individuals)

    def _evaluate (self, individuals : list[Individual] ) -> None :
        for ind in individuals :
            if ind.fitness is None :
                ind.fitness = self.problem.evaluate(ind.chromosome)

    def _create_offspring(
        self, population: Population, rng: np.random.Generator , pc :float , pm :float
    ) -> list[Individual]:
        num_offspring = min(
            getattr(
                self.replacement,
                "num_replace",
                getattr(self.replacement, "num_offspring", self.population_size),
            ),
            self.population_size,
        )
        # Step 3: Select parent pairs via the injected SelectionOperator (polymorphism).
        parents = self.selection.select(population, num_offspring, rng, minimize=self.minimize)

        offspring: list[Individual] = []

        for i in range(0, len(parents), 2):
            p1 = parents[i]
            p2 = parents[i + 1] if i + 1 < len(parents) else parents[0]

            # Step 4: Apply CrossoverOperator with probability Pc.
            if rng.random() < pc:
                c1, c2 = self.crossover.crossover(p1.chromosome, p2.chromosome, rng)
                crossed = True
            else:
                c1, c2 = p1.chromosome.copy(), p2.chromosome.copy()
                crossed = False

            for parent, child_chrom in ((p1, c1), (p2, c2)):
                # Step 5: Apply MutationOperator with probability Pm.
                mutated_chrom = self.mutation.mutate(child_chrom, rng, pm)

                # Optimization (Q4.4): reuse parent fitness if clone was untouched!
                if not crossed and np.array_equal(mutated_chrom.genes, parent.chromosome.genes):
                    offspring.append(Individual(mutated_chrom, fitness=parent.fitness))
                else:
                    offspring.append(Individual(mutated_chrom))

        return offspring[:num_offspring]

    def _record_stats(
    self,
    population: Population,
    history_best: list[float],
    history_mean: list[float],
    history_median: list[float],
    history_std: list[float],
    history_diversity: list[float],
) -> None:
        fitnesses = np.array([ind.fitness for ind in population.individuals], dtype=np.float64)
        gene_matrix = np.array(
            [ind.chromosome.genes for ind in population.individuals], dtype=np.float64
        )

        history_best.append(population.best(self.minimize).fitness)
        history_mean.append(float(np.mean(fitnesses)))
        history_median.append(float(np.median(fitnesses)))
        history_std.append(float(np.std(fitnesses)))
        history_diversity.append(float(np.mean(np.std(gene_matrix, axis=0))))

    def run(self) -> OptimizationResult :

        current_pc = self.crossover_prob
        current_pm = self.mutation_prob

        if self.rate_adapter is not None:
            self.rate_adapter.reset()


        # Reproducibility (Q4.5): local seeded NumPy Generator + reset stateful helpers.
        start_time = time.perf_counter()
        rng = np.random.default_rng(self.seed) 
        self.stopping_criterion.reset()

        history_best : list[float] = []
        history_mean : list[float] = []
        history_median : list[float] = []
        history_std : list[float] = []
        history_diversity : list[float] = []
        history_pc : list[float] = []
        history_pm : list[float] = []

        # --- Standard 10-Step Evolutionary Pipeline (Brief p. 6) ---

        # Step 1: Initialize random population using Problem.create_random_chromosome().
        population = self._initialize_population(rng)
        # Step 2: Evaluate initial population fitness (Gen 0).
        self._evaluate(population.individuals)
        # Step 8 (Gen 0): Record initial statistics before entering the loop.
        self._record_stats(
            population , history_best , history_mean , history_median , history_std , history_diversity
        )
        history_pc.append(current_pc)
        history_pm.append(current_pm)

        # Step 9: Loop until the decoupled StoppingCriterion says to stop.
        generation = 0 
        while not self.stopping_criterion.should_stop(generation, population, self.minimize):

            # Steps 3, 4 & 5: Selection, crossover (Pc), and mutation (Pm).
            offspring = self._create_offspring(population, rng , current_pc , current_pm)
            # Step 6: Evaluate only newly modified offspring (skips untouched clones).
            self._evaluate(offspring)
            # Step 7: Build next generation via ReplacementStrategy.
            next_individuals = self.replacement.replace(population, offspring, minimize=self.minimize)

            population = (
                next_individuals
                if isinstance(next_individuals, Population)
                else Population(next_individuals)
            )

            # Optional Variant 5 (Memetic GA): Lamarckian local refinement on the best individual.
            if self.local_search is not None:
                best_ind = population.best(self.minimize)
                best_idx = population.individuals.index(best_ind)
                population.individuals[best_idx] = self.local_search.refine(
                    best_ind, self.problem, rng, self.minimize
                )

            # Optional Variant 4 (Adaptive GA): update Pc and Pm from population fitness std.
            if self.rate_adapter is not None:
                current_pc, current_pm = self.rate_adapter.update(population)

            generation += 1

            # Step 8: Record generation statistics (best, mean, median, std, diversity, Pc, Pm).
            self._record_stats(
                population, history_best, history_mean, history_median, history_std, history_diversity
            )
            history_pc.append(current_pc)
            history_pm.append(current_pm)

        # Step 10: Return OptimizationResult with best solution + full convergence history.
        best_ind = population.best(self.minimize).copy()
        
        return OptimizationResult(
            best_individual=best_ind,
            best_fitness=best_ind.fitness,
            generations_run=generation,
            elapsed_time=time.perf_counter() - start_time,
            history_best=history_best,
            history_mean=history_mean,
            history_median=history_median,
            history_std=history_std,
            history_diversity=history_diversity,
            history_pc=history_pc,
            history_pm=history_pm,
        )


# Backwards-compatible alias for the earlier class name.
Engine = GeneticAlgorithm



