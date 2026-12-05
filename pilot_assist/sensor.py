"""Simulated depth-sensor effects: ray noise, field of view and range, delay."""

import numpy as np
from geometry import get_distances


def add_noise(obstacle, position, std_dev, growth_rate, rng):
    """Simulate depth-sensor noise by moving obstacle points along their rays.

    Each point is pushed nearer to or farther from the drone along its own
    ray (the line from the drone to that point), by a random distance
    error drawn from a normal distribution with mean 0. Each point has its
    own ray, regardless of where the camera faces.

    Sideways (perpendicular) error is assumed to be zero: like a depth
    camera, the direction to each point is treated as known exactly, and
    only the measured distance is wrong. Real sensors have a tiny
    sideways error too, which this ignores.

    The spread grows with distance, so far points are less precise:
    sigma_i = std_dev + growth_rate * d_i, where d_i is the true distance
    to point i. A growth_rate of 0 gives the same spread at every
    distance; std_dev and growth_rate both 0 return the points unchanged.

    Call this once per time step with the same generator, so each step
    gets fresh noise while the whole run stays repeatable from the seed.

    Args:
        obstacle (np.ndarray): True obstacle points, shape (M, 2). Each
            row is (x, y) in metres.
        position (np.ndarray): Current drone position (x, y) in metres,
            shape (2,).
        std_dev (float): Base standard deviation of the distance error in
            metres, the spread at distance 0.
        growth_rate (float): Extra standard deviation per metre of
            distance (unitless; 0.05 means 5% of the distance).
        rng (np.random.Generator): Random number generator to draw the
            noise from. Created once per run, not inside this function.

    Returns:
        np.ndarray: Noisy obstacle points, shape (M, 2), in metres.
    """
    d_obstacle_arr, distance_obstacle_arr = get_distances(obstacle, position)
    # [:, np.newaxis]: (M,) to (M,1) so each row is divided by its own distance
    d_hat_arr = d_obstacle_arr / distance_obstacle_arr[:, np.newaxis]

    std_dev_arr = std_dev + (growth_rate * distance_obstacle_arr)  # (M,)

    noise = rng.normal(
        loc=0, scale=std_dev_arr, size=obstacle.shape[0]
    )  # (M,), m: one distance error per point

    ray_direction_noise = noise[:, np.newaxis] * d_hat_arr  # (M, 2), m, (x, y) offsets

    noisy_obstacle = obstacle + ray_direction_noise

    return noisy_obstacle


def add_fov(obstacle, position, camera_direction, fov_angle, fov_range):
    """Determine which obstacle points the camera can see.

    A point is visible if it lies within the camera's field-of-view angle,
    centred on the camera direction, and within the camera's range. The
    angle check uses the dot product of each point's unit direction with
    the camera direction: a point is inside the field of view when
    d . c >= cos(fov_angle / 2). A field of view of 360 degrees or more
    skips the angle check entirely, so every direction is visible; the
    range limit still applies.

    Returns a boolean mask rather than the visible points themselves, so
    the caller can log the full set of points (a fixed size every step)
    alongside the mask, pass only the visible points to the filter,
    and later map the filter's per-point results back onto all points.
    No occlusion is modelled: points hidden behind other surfaces still
    count as visible if they are within the angle and range.

    Args:
        obstacle (np.ndarray): Obstacle points as measured by the sensor
            (already noisy, if noise is on), shape (M, 2), in metres.
        position (np.ndarray): Current drone position (x, y) in metres,
            shape (2,).
        camera_direction (np.ndarray): Unit vector the camera faces,
            shape (2,).
        fov_angle (float): Total field-of-view angle in degrees. 360 or
            more means the camera sees in every direction.
        fov_range (float): Maximum distance the camera can see, in
            metres. np.inf means unlimited.

    Returns:
        np.ndarray: Boolean mask of shape (M,). True where the point is
            visible, False where it is not.
    """
    d_obstacle_arr, distance_obstacle_arr = get_distances(
        obstacle, position
    )  # (M, 2), (M,)
    # Allowing 360 to be passed results in a situation where the threshold becomes
    # cos(180) = -1. Being a float, the dot product could come out slightly lower than -1
    # This puts it below the threshold and it won't be seen. While this can happen on the
    # boundary of any fov, the point of 360 is to see all points, and this ensures that
    if fov_angle < 360:
        # Inside if statement because the else statement doesn't need directions
        d_hat_arr = d_obstacle_arr / distance_obstacle_arr[:, np.newaxis]  # (M, 2)

        fov_rad = np.deg2rad(fov_angle)

        # One dot product per point: each row of obstacle direction with the camera direction
        d_hat_c_multiplication = d_hat_arr @ camera_direction  # (M,)

        # d . c = |d||c|cos(theta) = cos(theta). so d dot c = cos(theta)
        # Max amount theta can be is FOV angle / 2 (fov on one side of the camera direction)
        points_in_view_mask = (d_hat_c_multiplication >= np.cos(fov_rad / 2)) & (
            distance_obstacle_arr <= fov_range
        )
        return points_in_view_mask
    else:
        points_in_view_mask = distance_obstacle_arr <= fov_range
        return points_in_view_mask


def add_delay(positions_arr, obstacle_log, seen_mask_log, delay_steps, step):
    """Return the drone's view of the world from delay_steps steps ago.

    Simulates sensing delay: the safety filter receives the snapshot that
    was captured delay_steps steps in the past, made up of the drone's
    position at that moment and the visible obstacle readings measured
    from there. The drone itself still moves from its real, current
    position, so the filter acts on slightly out-of-date relative distances.

    The visibility mask used to select the points is returned as well, so
    the caller can map anything the filter computes per point (such as the
    influence mask) back onto the full set of obstacle points.

    The delayed index is clamped at 0, so for the first delay_steps steps
    (before that much history exists) the first snapshot is used, as if
    the drone had been hovering at its starting position. Clamping also
    prevents negative indices, which would wrap around to the unfilled end
    of the arrays.

    Args:
        positions_arr (np.ndarray): Drone positions so far, shape (N, 2),
            in metres.
        obstacle_log (np.ndarray): Noisy obstacle readings at each step,
            shape (N - 1, M, 2), in metres. Must already contain the
            current step's readings.
        seen_mask_log (np.ndarray): Visibility mask at each step, shape
            (N - 1, M). Must already contain the current step's mask.
        delay_steps (int): Sensing delay as a whole number of time steps.
            0 means no delay.
        step (int): Current loop step, starting at 1.

    Returns:
        tuple: A tuple (delayed_position, delayed_visible_points,
            delayed_mask):
            delayed_position (np.ndarray): Drone position at the delayed
                step, shape (2,), in metres.
            delayed_visible_points (np.ndarray): Obstacle readings that
                were visible at the delayed step, shape (K, 2), in metres,
                where K is the number of True entries in delayed_mask.
            delayed_mask (np.ndarray): Visibility mask used to select
                those points, shape (M,).
    """
    # step - 1 since logs start at index 0. Clamp at 0 so negative indices don't wrap
    delay_index = max(0, (step - 1) - delay_steps)

    delayed_position = positions_arr[delay_index]
    delayed_obstacle_arr = obstacle_log[delay_index]
    delayed_mask_arr = seen_mask_log[delay_index]

    # Filter out all points that weren't in the fov at that time
    delayed_fov_obstacle_arr = delayed_obstacle_arr[delayed_mask_arr]
    return delayed_position, delayed_fov_obstacle_arr, delayed_mask_arr
