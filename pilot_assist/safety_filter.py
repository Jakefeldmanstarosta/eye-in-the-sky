"""Minimally invasive safety filter that limits closing speed toward obstacles."""

import numpy as np
from geometry import get_distances
from config import (
    EPSILON_DISTANCE,
    SAFETY_BUFFER_DISTANCE,
    TIME_TO_BUFFER_THRESHOLD,
    EPSILON_ALLOWED_SPEED,
    MAX_FILTER_PASSES,
)


def safety_filter(commanded_velocity, position, obstacle):
    """Limit the commanded velocity so the drone stays out of every safety buffer.

    Each obstacle point sets a limit on how fast the drone may move toward
    it: (distance to its buffer) / TIME_TO_BUFFER_THRESHOLD, and never below
    zero. Inside a point's buffer the limit is zero, so the drone cannot get
    any closer to it (freeze); sideways and backwards motion are allowed.

    Starting from the commanded velocity, the most-violated limit is fixed
    by removing the excess speed toward that point, then every point is
    checked again. This repeats until no limit is exceeded. Only motion
    toward obstacle points is ever reduced, so the result is never faster
    than the command. If no safe velocity is found within the pass limit,
    zero velocity is returned, which satisfies every limit.

    Also returns an influence mask marking the points that shaped the
    result: those whose limit the final velocity sits on (speed toward
    the point >= allowed - EPSILON_ALLOWED_SPEED). Removing any of these
    points would change the result; removing any other point would not.
    Points that were violated by the command but fixed for free when
    another point was fixed are not marked. The mask is all False when no
    adjustment was needed, and also when the pass limit was hit.

    Points within EPSILON_DISTANCE of the drone are skipped, since the
    direction to them is undefined; they are never marked as influential.

    Args:
        commanded_velocity (np.ndarray): Velocity (vx, vy) commanded by the
            pilot in m/s, shape (2,).
        position (np.ndarray): Current drone position (x, y) in metres,
            shape (2,).
        obstacle (np.ndarray): Obstacle points, shape (K, 2). Each row is
            (x, y) in metres.

    Returns:
        tuple: A tuple (safe_velocity, influence_mask):
            safe_velocity (np.ndarray): Safe velocity (vx, vy) in m/s,
                shape (2,). Equal to the commanded velocity if no
                adjustment was needed.
            influence_mask (np.ndarray): Boolean mask of shape (K,), one
                entry per point received. True where the point's limit
                shaped the safe velocity.
    """
    # DISTANCE CALCULATIONS:
    d_obstacle_arr, distance_obstacle_arr = get_distances(obstacle, position)
    # Skip points on top of the drone: the direction to them is undefined
    # The rest are still checked, so the pilot can move away without making it worse
    outside_object = distance_obstacle_arr > EPSILON_DISTANCE  # (M,), bool
    d_obstacle_arr = d_obstacle_arr[outside_object]
    distance_obstacle_arr = distance_obstacle_arr[outside_object]
    # [:, np.newaxis]: (M,) to (M,1), so that each row is divided by its own distance
    d_hat_arr = (
        d_obstacle_arr / distance_obstacle_arr[:, np.newaxis]
    )  # (M, 2), m, (x, y)

    # PARALLEL SPEED CALCULATION:
    # Closing speed toward each point (positive -> moving toward it)
    speed_par_arr = d_hat_arr @ commanded_velocity  # (M,), m/s

    # FUTURE COLLISION CHECK:
    # If velocity is not in the direction of any points, return the velocity as it is along with influential points (all False)
    if np.all(speed_par_arr <= 0):
        return commanded_velocity, np.zeros(obstacle.shape[0], dtype=bool)

    # MOVING TOWARDS AT LEAST ONE POINT:
    # CREATE SAFETY BUFFERS:
    # Add buffer around each point. Extra margin so a late or imperfect correction ends up in the buffer, not the obstacle
    distance_buffer_arr = distance_obstacle_arr - SAFETY_BUFFER_DISTANCE  # (M,), m

    # FILTER VELOCITY:
    # Allowed closing speed = (distance to buffer) / T. Inside the buffer that
    # distance is negative, so clamp to 0: freeze towards the object, but never push away (pilot stays in control)
    allowed_speed_par_arr = np.maximum(
        0, distance_buffer_arr / TIME_TO_BUFFER_THRESHOLD
    )  # (M,), m/s

    # SOLVER:
    # Adjust the commanded velocity until every limit is met, by repeatedly fixing the
    # most-violated one (safe, but not always the closest safe velocity)

    # Starts from the pilot's command; each pass then refines this
    # .copy(): changing the filtered velocity doesn't accidentally change the commanded velocity
    filtered_commanded_velocity = commanded_velocity.copy()

    num_of_loops = 0
    # Loop while any speed is greater than its limit. Tolerance stops float rounding from looping forever
    while (speed_par_arr > allowed_speed_par_arr + EPSILON_ALLOWED_SPEED).any():
        diff_speed_vs_allowed = speed_par_arr - allowed_speed_par_arr

        greatest_diff_index = np.argmax(diff_speed_vs_allowed)

        # CURRENT VELOCITY CALCULATIONS
        # Use speed of the point with greatest violation
        speed_par = speed_par_arr[greatest_diff_index]
        v_par = d_hat_arr[greatest_diff_index] * speed_par
        v_perp = filtered_commanded_velocity - v_par

        # FILTERED VELOCITY CALCULATIONS
        filtered_speed_par = allowed_speed_par_arr[greatest_diff_index]
        filtered_v_par = d_hat_arr[greatest_diff_index] * filtered_speed_par
        # Slows down the parallel speed, keeps the original perpendicular speed
        filtered_commanded_velocity = filtered_v_par + v_perp

        # Recheck closing speeds. If no violations, loop will end
        speed_par_arr = d_hat_arr @ filtered_commanded_velocity

        num_of_loops += 1
        # In the event the solver doesn't find a safe velocity in the max number of passes,
        # set the velocity to zero and recheck the closing speeds. Now it will pass all checks, ending the loop
        if num_of_loops > MAX_FILTER_PASSES:
            filtered_commanded_velocity = np.zeros(2)
            speed_par_arr = d_hat_arr @ filtered_commanded_velocity

    # If a point's closing speed is at its limit (within some tolerance), it influenced the filter
    influence_point_mask = (
        speed_par_arr >= allowed_speed_par_arr - EPSILON_ALLOWED_SPEED
    )

    # Above mask only contains points that were not at the same position as the
    # drone. Create a mask of size all points (even ones at same position) and
    # place the above mask values in their respective spots
    influence_point_mask_full = np.zeros(obstacle.shape[0], dtype=bool)
    influence_point_mask_full[outside_object] = influence_point_mask

    return filtered_commanded_velocity, influence_point_mask_full
