import numpy as np
from typing import Callable

def random_search(
    function: Callable[[np.ndarray], float],
    bounds: list[tuple[float, float]],
    budget: int
) -> tuple[float, np.ndarray]:
    # Convert bounds to numpy array for easier manipulation
    bounds_array = np.array(bounds)

    # Initialize evaluation counter
    evals = 0

    # Initialize best solution
    best_solution = np.random.uniform(bounds_array[:, 0], bounds_array[:, 1])
    best_objective = function(best_solution)
    evals += 1

    # Perform random search
    while evals < budget:
        # Generate a new random solution
        new_solution = np.random.uniform(bounds_array[:, 0], bounds_array[:, 1])

        # Evaluate the new solution
        new_objective = function(new_solution)
        evals += 1

        # Update the best solution if the new solution is better
        if new_objective < best_objective:
            best_solution = new_solution
            best_objective = new_objective

        # If the budget is exhausted, return the best solution found so far
        if evals >= budget:
            break

    # Return the best solution found
    return best_objective, best_solution