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

    # Population size
    population_size = 100

    # Step size for random walk
    step_size = 0.1

    # Initialize population
    population = np.random.uniform(bounds_array[:, 0], bounds_array[:, 1], size=(population_size, len(bounds)))

    # Evaluate the initial population
    population_objectives = np.array([function(individual) for individual in population])
    evals += population_size

    # Perform simulated annealing
    temperature = 1.0
    cooling_rate = 0.99
    best_solution = population[np.argmin(population_objectives)]
    best_objective = np.min(population_objectives)

    while evals < budget:
        # Select a random individual
        index = np.random.randint(population_size)
        individual = population[index]

        # Generate a new solution by perturbing the individual
        new_solution = individual + np.random.uniform(-step_size, step_size, size=len(bounds))

        # Ensure new solution is within bounds
        new_solution = np.clip(new_solution, bounds_array[:, 0], bounds_array[:, 1])

        # Evaluate the new solution
        new_objective = function(new_solution)
        evals += 1

        # If the new solution is better, accept it
        if new_objective < population_objectives[index]:
            population[index] = new_solution
            population_objectives[index] = new_objective

            # Update the best solution if necessary
            if new_objective < best_objective:
                best_solution = new_solution
                best_objective = new_objective

        # If the new solution is not better, accept it with a probability based on the current temperature
        else:
            probability = np.exp((population_objectives[index] - new_objective) / temperature)
            if np.random.rand() < probability:
                population[index] = new_solution
                population_objectives[index] = new_objective

        # Decrease the temperature
        temperature *= cooling_rate

        # If the budget is exhausted, return the best solution found so far
        if evals >= budget:
            break

    # Return the best solution found
    return best_objective, best_solution