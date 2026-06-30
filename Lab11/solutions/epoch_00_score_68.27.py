import numpy as np 
from typing import Callable

def new_metaheuristic(
	function: Callable[[np.ndarray], float], 
    bounds: list[tuple[float, float]], 
    budget: int
) -> tuple[float, np.ndarray]:
    """
    Novel Metaheuristic Algorithm: Random Search with Halving

    This algorithm performs a random search over the given bounds, 
    evaluating the objective function at each point. 
    When the budget is exhausted, it returns the best solution found.

    Args:
    - function: The objective function to minimise.
    - bounds: A list of (lower, upper) pairs delimiting the search space for each dimension.
    - budget: The total number of objective-function evaluations the algorithm may perform.

    Returns:
    - A tuple containing the best objective value found and the corresponding decision vector.
    """

    # Initialize evaluation counter
    evals = 0

    # Initialize best solution
    best_solution = None
    best_objective = np.inf

    # Convert bounds to numpy array for easier manipulation
    bounds_array = np.array(bounds)

    # Perform random search
    while evals < budget:
        # Generate a random point within the bounds
        point = np.random.uniform(bounds_array[:, 0], bounds_array[:, 1])

        # Evaluate the objective function at the point
        objective = function(point)
        evals += 1

        # Update best solution if necessary
        if objective < best_objective:
            best_objective = objective
            best_solution = point

        # If budget is exhausted, return the best solution
        if evals == budget:
            break

    # Return the best solution found
    return best_objective, best_solution