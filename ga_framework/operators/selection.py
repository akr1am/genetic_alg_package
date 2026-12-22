from ga_framework.core.individual import Individual
from ga_framework.operators.base import SelectionOperator
import numpy as np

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


class SUSSelection(SelectionOperator) :

    def select(self, population, num_parents, rng, minimize = True)->list[Individual]:

        self._validate_inputs(population,num_parents)

        cdf = np.cumsum(self.find_probability(population,minimize=minimize)) # np.cumsum returns list of the cum probabilities 
        cdf = cdf / cdf [-1] # the end is garentees to be 1.0
        distance = 1 / num_parents

        start = rng.random()*distance
        pointers = [start + i*distance for i in range(num_parents)]
        selected = [] 
        i = 0 

        for ind , cum_prob in zip(population , cdf ) :
            while i < num_parents and pointers[i] < cum_prob :
                selected.append(ind.copy())
                i+=1
        return selected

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




class RankSelection(SelectionOperator):
    def select(self, population, num_parents, rng, minimize = True)-> list[Individual]:
        self._validate_inputs(population,num_parents) 

        sorted_population = sorted(population , key=lambda ind:ind.fitness , reverse=minimize)

        N = len(population)
        rank = np.arange(1, N + 1, dtype=float)
        probs = rank/rank.sum()
        indices = rng.choice(N, size=num_parents, replace=True, p=probs)

        return [sorted_population[i].copy() for i in indices]