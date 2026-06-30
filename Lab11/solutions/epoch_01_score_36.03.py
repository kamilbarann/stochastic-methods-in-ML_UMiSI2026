import numpy as np
from typing import Callable

def genetic_algorithm(
    function: Callable[[np.ndarray], float],
    bounds: list[tuple[float, float]],
    budget: int
) -> tuple[float, np.ndarray]:
    """
    Genetic Algorithm: Simple Evolutionary Strategy

    This algorithm evolves a population of candidate solutions over the given bounds, 
    evaluating the objective function at each point. 
    When the budget is exhausted, it returns the best solution found.

    Args:
    - function: The objective function to minimise.
    - bounds: A list of (lower, upper) pairs delimiting the search space for each dimension.
    - budget: The total number of objective-function evaluations the algorithm may perform.

    Returns:
    - A tuple containing the best objective value found and the corresponding decision vector.
    """

    # Set population size
    population_size = 50

    # Initialize evaluation counter
    evals = 0

    # Initialize best solution
    best_solution = None
    best_objective = np.inf

    # Convert bounds to numpy array for easier manipulation
    bounds_array = np.array(bounds)

    # Initialize population
    population = np.random.uniform(bounds_array[:, 0], bounds_array[:, 1], size=(population_size, len(bounds)))

    # Perform evolution
    while evals < budget:
        # Evaluate the objective function at each point in the population
        objectives = np.array([function(point) for point in population])
        evals += population_size

        # Update best solution if necessary
        for i, objective in enumerate(objectives):
            if objective < best_objective:
                best_objective = objective
                best_solution = population[i]

        # If budget is exhausted, return the best solution
        if evals >= budget:
            break

        # Select parents for crossover
        parents = population[np.argsort(objectives)[:population_size//2]]

        # Perform crossover
        offspring = np.zeros((population_size//2, len(bounds)))
        for i in range(population_size//2):
            parent1, parent2 = parents[np.random.choice(parents.shape[0], 2, replace=False)]
            offspring[i] = (parent1 + parent2) / 2

        # Perform mutation
        for i in range(offspring.shape[0]):
            if np.random.rand() < 0.1:
                offspring[i] += np.random.uniform(-1, 1, size=len(bounds))

        # Ensure offspring are within bounds
        offspring = np.clip(offspring, bounds_array[:, 0], bounds_array[:, 1])

        # Replace least fit individuals with offspring
        population[np.argsort(objectives)[-population_size//2:]] = offspring

    # Return the best solution found
    return best_objective, best_solution