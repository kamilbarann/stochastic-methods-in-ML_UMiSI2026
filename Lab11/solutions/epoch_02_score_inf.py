import numpy as np
from typing import Callable

def new_metaheuristic(
    function: Callable[[np.ndarray], float],
    bounds: list[tuple[float, float]],
    budget: int
) -> tuple[float, np.ndarray]:
    """
    Nelder-Mead Algorithm with Random Restarts

    This algorithm uses the Nelder-Mead method for local search and 
    restarts it randomly when the budget is not exhausted.

    Args:
    - function: The objective function to minimise.
    - bounds: A list of (lower, upper) pairs delimiting the search space for each dimension.
    - budget: The total number of objective-function evaluations the algorithm may perform.

    Returns:
    - A tuple containing the best objective value found and the corresponding decision vector.
    """

    # Convert bounds to numpy array for easier manipulation
    bounds_array = np.array(bounds)

    # Initialize evaluation counter
    evals = 0

    # Initialize best solution
    best_solution = None
    best_objective = np.inf

    # Perform random restarts
    while evals < budget:
        # Initialize simplex
        simplex = np.random.uniform(bounds_array[:, 0], bounds_array[:, 1], size=(10, len(bounds)))

        # Evaluate the objective function at each point in the simplex
        objectives = np.array([function(point) for point in simplex])
        evals += simplex.shape[0]

        # Update best solution if necessary
        for i, objective in enumerate(objectives):
            if objective < best_objective:
                best_objective = objective
                best_solution = simplex[i]

        # If budget is exhausted, return the best solution
        if evals >= budget:
            break

        # Perform Nelder-Mead iterations
        for _ in range(min(10, budget - evals)):
            # Sort simplex
            idx = np.argsort(objectives)
            simplex = simplex[idx]
            objectives = objectives[idx]

            # Calculate centroid
            centroid = np.mean(simplex[:-1], axis=0)

            # Calculate reflection point
            reflection = centroid + (centroid - simplex[-1])
            reflection = np.clip(reflection, bounds_array[:, 0], bounds_array[:, 1])

            # Evaluate reflection point
            reflection_objective = function(reflection)
            evals += 1

            # Update best solution if necessary
            if reflection_objective < best_objective:
                best_objective = reflection_objective
                best_solution = reflection

            # If budget is exhausted, return the best solution
            if evals >= budget:
                break

            # Update simplex
            if reflection_objective < objectives[-1]:
                if reflection_objective < objectives[0]:
                    # Expansion
                    expansion = centroid + 2 * (reflection - centroid)
                    expansion = np.clip(expansion, bounds_array[:, 0], bounds_array[:, 1])
                    expansion_objective = function(expansion)
                    evals += 1
                    if expansion_objective < reflection_objective:
                        simplex[-1] = expansion
                        objectives[-1] = expansion_objective
                    else:
                        simplex[-1] = reflection
                        objectives[-1] = reflection_objective
                else:
                    simplex[-1] = reflection
                    objectives[-1] = reflection_objective
            else:
                # Contraction
                contraction = centroid + 0.5 * (simplex[-1] - centroid)
                contraction = np.clip(contraction, bounds_array[:, 0], bounds_array[:, 1])
                contraction_objective = function(contraction)
                evals += 1
                if contraction_objective < objectives[-1]:
                    simplex[-1] = contraction
                    objectives[-1] = contraction_objective
                else:
                    # Shrink
                    simplex[1:] = (simplex[1:] + simplex[0]) / 2
                    objectives[1:] = np.array([function(point) for point in simplex[1:]])
                    evals += simplex.shape[0] - 1

    # Return the best solution found
    return best_objective, best_solution