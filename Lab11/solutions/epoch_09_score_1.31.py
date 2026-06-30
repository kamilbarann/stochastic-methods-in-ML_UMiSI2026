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

    # Population size
    population_size = 50

    # Initialize population
    population = np.random.uniform(bounds_array[:, 0], bounds_array[:, 1], size=(population_size, len(bounds)))

    # Evaluate the initial population
    population_objectives = np.array([function(individual) for individual in population])
    evals += population_size

    # Perform genetic algorithm
    while evals < budget:
        # Selection
        parents = population[np.argsort(population_objectives)[:int(population_size/2)]]

        # Crossover
        offspring = np.zeros((population_size - int(population_size/2), len(bounds)))
        for i in range(offspring.shape[0]):
            parent1, parent2 = parents[np.random.choice(int(population_size/2), 2, replace=False)]
            offspring[i] = (parent1 + parent2) / 2

        # Mutation
        for i in range(offspring.shape[0]):
            index = np.random.randint(offspring.shape[1])
            offspring[i, index] += np.random.uniform(-1, 1)

        # Ensure offspring is within bounds
        offspring = np.clip(offspring, bounds_array[:, 0], bounds_array[:, 1])

        # Evaluate the offspring
        offspring_objectives = np.array([function(individual) for individual in offspring])
        evals += offspring.shape[0]

        # Update the population
        population = np.vstack((parents, offspring))
        population_objectives = np.hstack((population_objectives[np.argsort(population_objectives)[:int(population_size/2)]], offspring_objectives))

        # If the budget is exhausted, return the best solution found so far
        if evals >= budget:
            break

    # Return the best solution found
    best_objective = np.min(population_objectives)
    best_solution = population[np.argmin(population_objectives)]
    return best_objective, best_solution