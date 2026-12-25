from ga_framework.core.adaptive import AdaptiveRateController
from ga_framework.core.engine import GeneticAlgorithm
from ga_framework.operators.replacement import (
    ElitistReplacement,
    GenerationalReplacement,
    SteadyStateReplacement,
)
def simple_ga(problem, selection, crossover, mutation, stopping_criterion, **kwargs) -> GeneticAlgorithm:
    return GeneticAlgorithm(
        problem=problem,
        selection=selection,
        crossover=crossover,
        mutation=mutation,
        replacement=GenerationalReplacement(),
        stopping_criterion=stopping_criterion,
        **kwargs,
    )
def elitist_ga(problem, selection, crossover, mutation, stopping_criterion, elitism_rate=0.05, **kwargs) -> GeneticAlgorithm:
    return GeneticAlgorithm(
        problem=problem,
        selection=selection,
        crossover=crossover,
        mutation=mutation,
        replacement=ElitistReplacement(elitism_rate=elitism_rate),
        stopping_criterion=stopping_criterion,
        **kwargs,
    )
def steady_state_ga(problem, selection, crossover, mutation, stopping_criterion, num_replace=2, **kwargs) -> GeneticAlgorithm:
    return GeneticAlgorithm(
        problem=problem,
        selection=selection,
        crossover=crossover,
        mutation=mutation,
        replacement=SteadyStateReplacement(num_replace=num_replace),
        stopping_criterion=stopping_criterion,
        **kwargs,
    )
def adaptive_ga(problem, selection, crossover, mutation, stopping_criterion, rate_adapter=None, elitism_rate=0.05, **kwargs) -> GeneticAlgorithm:
    return GeneticAlgorithm(
        problem=problem,
        selection=selection,
        crossover=crossover,
        mutation=mutation,
        replacement=ElitistReplacement(elitism_rate=elitism_rate),
        stopping_criterion=stopping_criterion,
        rate_adapter=rate_adapter or AdaptiveRateController(),
        **kwargs,
    )
def memetic_ga(problem, selection, crossover, mutation, stopping_criterion, local_search, elitism_rate=0.05, **kwargs) -> GeneticAlgorithm:
    return GeneticAlgorithm(
        problem=problem,
        selection=selection,
        crossover=crossover,
        mutation=mutation,
        replacement=ElitistReplacement(elitism_rate=elitism_rate),
        stopping_criterion=stopping_criterion,
        local_search=local_search,
        **kwargs,
    )