# =============================================================================
# OWNER: P2 (2/5 Python) — Selection, Replacement & Stopping Criteria
# BRIEF LANDMARK: Part I — Task 3A & Figure 2 (p. 3-4), Q3.1 & Q3.2
# WHAT THIS FILE DOES: Implements all 4 selection methods (Roulette Wheel, SUS,
#   Tournament, and Rank) that control "selection pressure" during evolution.
# =============================================================================

from ga_framework.core.individual import Individual
from ga_framework.operators.base import SelectionOperator
import numpy as np


# 1. Roulette Wheel (Fitness-Proportionate):
#    Imagine a pie chart where better individuals get a bigger slice.
#    Spin the wheel num_parents times independently (high variance).
class RouletteWheelSelection(SelectionOperator):

    def select(
        self, population, num_parents, rng, minimize: bool = True
    ) -> list[Individual]:
        self._validate_inputs(population, num_parents)
        probs = self.find_probability(population, minimize=minimize)
        indices = rng.choice(
            len(population), size=num_parents, replace=True, p=probs
        )
        return [population[i].copy() for i in indices]


# 2. Stochastic Universal Sampling (SUS):
#    Same pie chart as Roulette, EXCEPT we spin ONCE using num_parents equally
#    spaced pointers around the wheel. This guarantees fairer representation
#    and lower sampling variance (Figure 2, left panel).
class SUSSelection(SelectionOperator) :

    def select(self, population, num_parents, rng, minimize = True)->list[Individual]:

        self._validate_inputs(population,num_parents)

        # Build cumulative probabilities from 0 to 1 (the pie chart boundaries).
        cdf = np.cumsum(self.find_probability(population,minimize=minimize))
        cdf = cdf / cdf [-1]  # Force exact 1.0 to avoid floating-point rounding drift.
        distance = 1 / num_parents

        # Pick one random starting angle, then place equally spaced pointers.
        start = rng.random()*distance
        pointers = [start + i*distance for i in range(num_parents)]
        selected = [] 
        i = 0 

        # Walk around the wheel once and pick whichever slice each pointer lands in.
        for ind , cum_prob in zip(population , cdf ) :
            while i < num_parents and pointers[i] < cum_prob :
                selected.append(ind.copy())
                i+=1
        return selected


# 3. Tournament Selection:
#    Pick k random candidates and keep the winner. Bigger tournament_size (k)
#    means stronger selection pressure (faster convergence, less diversity).
class TournamentSelection (SelectionOperator) :
    def __init__(self , tournament_size : int = 3 ):
        if not isinstance(tournament_size,(int,np.integer)) or isinstance(tournament_size,bool):
            raise ValueError("tournament size should be integer")
        
        if tournament_size <= 0 :
            raise ValueError("tournament size should be positive integer")

        self.tournament_size = int(tournament_size)
        
      
        
    def select(self, population, num_parents, rng, minimize = True)-> list[Individual]:
        self._validate_inputs(population, num_parents)

        parents = []
        # Never ask to sample more competitors than exist in the population.
        tournament_size = min(self.tournament_size, len(population))
        for _ in range(num_parents):
            indices = rng.choice(
                len(population), size=tournament_size, replace=False
            )
            winner = (
                min if minimize else max
            )(indices, key=lambda index: population[index].fitness)
            parents.append(population[winner].copy())

        return parents


# 4. Rank Selection:
#    Sort individuals from worst (rank 1) to best (rank N) and assign probability
#    proportional to rank. Prevents one "super-individual" from taking over early
#    (Figure 2, middle panel).
class RankSelection(SelectionOperator):
    def select(self, population, num_parents, rng, minimize = True)-> list[Individual]:
        self._validate_inputs(population,num_parents) 

        # Sort worst -> best (for minimization, descending fitness puts worst first).
        sorted_population = sorted(population , key=lambda ind:ind.fitness , reverse=minimize)

        N = len(population)
        rank = np.arange(1, N + 1, dtype=float)
        probs = rank/rank.sum()
        indices = rng.choice(N, size=num_parents, replace=True, p=probs)

        return [sorted_population[i].copy() for i in indices]