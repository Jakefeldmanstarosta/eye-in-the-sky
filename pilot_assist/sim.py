"""Flight simulation loop: pilot, sensor, safety filter, motion."""

import numpy as np

from config import EPSILON_ZERO_VELOCITY
from sensor import add_delay, add_fov, add_noise


# FLIGHT SIMULATION:
def fly(
    dt,
    duration,
    pilot,
    safety_filter,
    obstacle,
    noise_seed=0,
    noise_level=0,
    growth_rate=0,
    fov_angle=360,
    fov_range=np.inf,
    delay=0,
    starting_position=(0, 0),
):
    """Limit the commanded velocity so the drone stays out of every safety buffer.

    Each obstacle point sets a limit on how fast the drone may move toward
    it: (distance to its buffer) / TIME_TO_BUFFER_THRESHOLD, and never below
    zero. Inside a point's buffer the limit is zero, so the drone cannot get
    any closer to it (freeze); sideways and backwards motion are allowed.

    Starting from the commanded velocity, the most-violated limit is fixed
    by removing the excess speed toward that point, then every point is
    checked again. This repeats until no limit is exceeded. Only motion
    toward obstacle points is ever reduced, so the result is never faster
    than the command. If no safe velocity is found within MAX_FILTER_PASSES,
    zero velocity is returned, which satisfies every limit.

    Also returns an influence mask marking the points that shaped the
    result: those whose limit the final velocity sits on (speed toward
    the point >= allowed - EPSILON_ALLOWED_SPEED). Removing any of these
    points would change the result; removing any other point would not.
    Points that were violated by the command but fixed for free when
    another point was fixed are not marked. The mask is all False when no
    adjustment was needed. If the pass limit is hit, the points whose limit
    is zero (inside their buffer) are marked, since those forced the stop.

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
    # MOTION:
    # +1: positions at both t = 0 and t = duration (n intervals, n + 1 points)
    steps = round((duration / dt) + 1)
    positions_arr = np.zeros((steps, 2))  # (steps, 2), m, (x, y).
    positions_arr[0] = starting_position

    # VELOCITY LOGS (FOR PLOTTING):
    # steps - 1: one velocity per interval between positions
    commanded_velocities_log = np.zeros((steps - 1, 2))  # (steps-1,2), m/s, (vx, vy)
    filtered_velocities_log = np.zeros((steps - 1, 2))
    # Not np.arange(0, duration, dt): repeatedly adding a float dt can drift
    # Multiplying integers once by dt will not.
    time_arr = np.arange(0, steps - 1) * dt  # (steps - 1,), s

    # REALISM:
    # NOISE:
    # Created once outside the loop: each step draws from new noise
    # Fixed seed: every run gets the same noise, so results are repeatable
    rng = np.random.default_rng(seed=noise_seed)
    # Logs a different array of noisy obstacle positions for each step in time (seen or not).
    # Used for plotting and delay
    noisy_obstacle_log = np.zeros(
        (steps - 1, *obstacle.shape)
    )  # (steps - 1, M, 2), m, (x, y)

    # FOV:
    # Set default camera direction: When velocity is zero, previous camera direction is used.
    # If zero on the first iteration this will be used as there is no previous
    camera_direction = np.array([1, 0])
    # Logs fov mask created in each iteration, stores which points the drone saw at each
    # point in time. Used for plotting and delay
    seen_mask_log = np.zeros(
        (steps - 1, obstacle.shape[0]), dtype=bool
    )  # (steps - 1, M), bool

    # DELAY:
    delay_steps = round(delay / dt)  # seconds to nearest whole number of steps

    # INFLUENCE POINTS:
    # Logs influence mask created in each iteration, stores which points had an effect on the
    # drone's velocity at each point in time. Used only for plotting
    influence_mask_log = np.zeros(
        (steps - 1, obstacle.shape[0]), dtype=bool
    )  # (steps - 1, M), bool

    # Simulate motion through time. Each step computes position[step] from position[step-1].
    # Initial position is already given
    for step in range(1, steps):
        # GET VELOCITY/SPEED:
        elapsed_time = (
            dt * step
        ) - dt  # Time at previous position (point being stepped from)
        commanded_velocity = pilot(elapsed_time)  # (2,), m/s, (vx, vy)
        commanded_speed = np.linalg.norm(commanded_velocity)  # m/s

        # REALISM:
        # NOISE:
        # Measured from the position being stepped from
        noisy_obstacle_arr = add_noise(
            obstacle, positions_arr[step - 1], noise_level, growth_rate, rng
        )  # (M, 2), m, (x, y)

        # FOV:
        # If commanded speed is non-zero (within some tolerance), camera direction becomes
        # the direction of the velocity.
        # If zero (within some tolerance), keep the previous direction
        if commanded_speed > EPSILON_ZERO_VELOCITY:
            camera_direction = commanded_velocity / commanded_speed
        # Stores which noisy points were in the fov
        seen_noisy_obstacle_mask = add_fov(
            noisy_obstacle_arr,
            positions_arr[step - 1],
            camera_direction,
            fov_angle,
            fov_range,
        )  # (M,), bool

        # DELAY:
        # Update logs first: add_delay reads this step's entry when delay is 0
        noisy_obstacle_log[step - 1] = noisy_obstacle_arr
        seen_mask_log[step - 1] = seen_noisy_obstacle_mask
        # Snapshot from delay_steps ago. position, visible noisy points, and the mask that chose them.
        delayed_position, delayed_seen_noisy_obstacle_arr, delayed_mask_arr = add_delay(
            positions_arr, noisy_obstacle_log, seen_mask_log, delay_steps, step
        )

        # SAFETY FILTER:
        # Current velocity command, delayed view: position and seen noisy points from
        # delay_steps ago
        filtered_velocity, influence_mask = safety_filter(
            commanded_velocity, delayed_position, delayed_seen_noisy_obstacle_arr
        )

        # INFLUENCE POINTS:
        # The filters mask only covers the points it received. Put each value
        # back in its original slot (out of all M) using the delayed mask that chose them
        influence_point_mask = np.zeros(obstacle.shape[0], dtype=bool)
        influence_point_mask[delayed_mask_arr] = influence_mask

        # LOGS FOR PLOTTING
        commanded_velocities_log[step - 1] = commanded_velocity
        filtered_velocities_log[step - 1] = filtered_velocity
        influence_mask_log[step - 1] = influence_point_mask

        # MOVEMENT:
        # pos2 = pos1 + vdt, v being the filtered velocity returned from safety filter
        positions_arr[step] = positions_arr[step - 1] + filtered_velocity * dt

    # Return everything needed for plotting.
    return (
        positions_arr,
        commanded_velocities_log,
        filtered_velocities_log,
        time_arr,
        noisy_obstacle_log,
        seen_mask_log,
        influence_mask_log,
    )
