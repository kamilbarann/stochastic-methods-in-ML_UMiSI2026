import numpy as np
from typing import Callable

def simulated_annealing(
    function: Callable[[np.ndarray], float],
    bounds: list[tuple[float, float]],
    budget: int
) -> tuple[float, np.ndarray]:
    # Convert bounds to numpy array for easier manipulation
    bounds_array = np.array(bounds)

    # Initialize evaluation counter
    evals = 0

    # Initialize current solution
    current_solution = np.random.uniform(bounds_array[:, 0], bounds_array[:, 1])
    current_objective = function(current_solution)
    evals += 1

    # Initialize best solution
    best_solution = current_solution.copy()
    best_objective = current_objective

    # Initialize temperature
    temperature = 1.0

    # Cooling rate
    cooling_rate = 0.99

    # Perform simulated annealing
    while evals < budget:
        # Generate a new solution by perturbing the current solution
        new_solution = current_solution + np.random.uniform(-1, 1, size=len(bounds)) * 0.1
        new_solution = np.clip(new_solution, bounds_array[:, 0], bounds_array[:, 1])

        # Evaluate the new solution
        new_objective = function(new_solution)
        evals += 1

        # Update the best solution if necessary
        if new_objective < best_objective:
            best_objective = new_objective
            best_solution = new_solution.copy()

        # Calculate the probability of accepting the new solution
        if new_objective < current_objective:
            probability = 1.0
        else:
            probability = np.exp((current_objective - new_objective) / temperature)

        # Accept the new solution with the calculated probability
        if np.random.rand() < probability:
            current_solution = new_solution
            current_objective = new_objective

        # Decrease the temperature
        temperature *= cooling_rate

        # If the budget is exhausted, return the best solution found so far
        if evals >= budget:
            break

    # Return the best solution found
    return best_objective, best_solution