import numpy as np
from typing import Callable

def new_metaheuristic(
    function: Callable[[np.ndarray], float],
    bounds: list[tuple[float, float]],
    budget: int
) -> tuple[float, np.ndarray]:
    # Convert bounds to numpy array for easier manipulation
    bounds_array = np.array(bounds)

    # Initialize evaluation counter
    evals = 0

    # Initialize best solution
    best_solution = None
    best_objective = np.inf

    # Perform a single run of Differential Evolution
    population_size = 10 * len(bounds)
    population = np.random.uniform(bounds_array[:, 0], bounds_array[:, 1], size=(population_size, len(bounds)))
    for i in range(population_size):
        objective = function(population[i])
        evals += 1
        if objective < best_objective:
            best_objective = objective
            best_solution = population[i]
        if evals >= budget:
            break

    # Perform Differential Evolution iterations
    while evals < budget:
        # Compute differences
        differences = population[np.random.choice(population_size, size=3, replace=False)] - population[np.random.choice(population_size)]
        # Generate trial solutions
        trial_solutions = np.clip(population[np.random.choice(population_size)] + 0.8 * differences, bounds_array[:, 0], bounds_array[:, 1])
        # Evaluate trial solutions
        for j in range(population_size):
            trial_objective = function(trial_solutions[j])
            evals += 1
            if evals >= budget:
                break
            if trial_objective < function(population[j]):
                population[j] = trial_solutions[j]
                if trial_objective < best_objective:
                    best_objective = trial_objective
                    best_solution = trial_solutions[j]
            if evals >= budget:
                break
        if evals >= budget:
            break

    # Return the best solution found
    return best_objective, best_solution