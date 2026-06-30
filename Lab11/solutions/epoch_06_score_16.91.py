import numpy as np
from typing import Callable

def genetic_algorithm(
    function: Callable[[np.ndarray], float],
    bounds: list[tuple[float, float]],
    budget: int
) -> tuple[float, np.ndarray]:
    # Convert bounds to numpy array for easier manipulation
    bounds_array = np.array(bounds)

    # Initialize evaluation counter
    evals = 0

    # Initialize population size
    population_size = 50

    # Initialize current population
    population = np.random.uniform(bounds_array[:, 0], bounds_array[:, 1], size=(population_size, len(bounds)))

    # Evaluate the initial population
    objectives = np.array([function(individual) for individual in population])
    evals += population_size

    # Perform genetic algorithm
    while evals < budget:
        # Selection
        parents = population[np.argsort(objectives)]

        # Crossover
        offspring = np.zeros((population_size // 2, len(bounds)))
        for i in range(population_size // 2):
            parent1, parent2 = parents[i], parents[population_size - 1 - i]
            crossover_point = np.random.randint(1, len(bounds))
            offspring[i, :crossover_point] = parent1[:crossover_point]
            offspring[i, crossover_point:] = parent2[crossover_point:]

        # Mutation
        for i in range(population_size // 2):
            mutation_index = np.random.randint(len(bounds))
            offspring[i, mutation_index] += np.random.uniform(-1, 1) * 0.1
            offspring[i, mutation_index] = np.clip(offspring[i, mutation_index], bounds_array[mutation_index, 0], bounds_array[mutation_index, 1])

        # Evaluate the offspring
        offspring_objectives = np.array([function(individual) for individual in offspring])
        evals += population_size // 2

        # Update the population
        population = np.vstack((parents[:population_size // 2], offspring))
        objectives = np.hstack((objectives[np.argsort(objectives)[:population_size // 2]], offspring_objectives))

        # If the budget is exhausted, return the best solution found so far
        if evals >= budget:
            break

    # Return the best solution found
    best_index = np.argmin(objectives)
    return objectives[best_index], population[best_index]