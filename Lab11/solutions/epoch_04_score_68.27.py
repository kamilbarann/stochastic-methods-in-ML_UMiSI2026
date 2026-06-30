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
    best_solution = None
    best_objective = np.inf

    # Perform random search
    while evals < budget:
        # Generate a random solution within the bounds
        solution = np.random.uniform(bounds_array[:, 0], bounds_array[:, 1])
        
        # Evaluate the solution
        objective = function(solution)
        evals += 1

        # Update the best solution if necessary
        if objective < best_objective:
            best_objective = objective
            best_solution = solution

        # If the budget is exhausted, return the best solution found so far
        if evals >= budget:
            break

    # Return the best solution found
    return best_objective, best_solution