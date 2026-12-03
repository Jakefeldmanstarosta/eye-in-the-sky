"""Distance and displacement helpers shared by the sensor and filter."""

import numpy as np


def get_distances(obstacle, position):
    """Compute the displacement and distance from the drone to each obstacle point.

    The displacement vectors are returned as well as the distances, so
    callers can normalize them into unit directions when they need to,
    after any checks for points too close to the drone.

    Args:
        obstacle (np.ndarray): Obstacle points, shape (M, 2). Each row is
            (x, y) in metres.
        position (np.ndarray): Drone position (x, y) in metres, shape (2,).

    Returns:
        tuple: A tuple (d_obstacle_arr, distance_obstacle_arr):
            d_obstacle_arr (np.ndarray): Displacement vectors from the
                drone to each point, shape (M, 2), in metres.
            distance_obstacle_arr (np.ndarray): Euclidean distance from
                the drone to each point, shape (M,), in metres.
    """
    d_obstacle_arr = obstacle - position
    # axis=-1 gives one norm per row (displacement vector), not one for the entire array
    distance_obstacle_arr = np.linalg.norm(d_obstacle_arr, axis=-1)
    return d_obstacle_arr, distance_obstacle_arr
