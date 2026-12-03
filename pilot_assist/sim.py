"""Flight simulation loop: pilot, sensor, safety filter, motion."""

import numpy as np
from config import EPSILON_ZERO_VELOCITY
from sensor import add_noise, add_fov, add_delay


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
    """Simulate the flight of the drone using commanded velocities from a pilot.

    Each step: the pilot gives a commanded velocity; the camera turns to
    face the commanded direction (keeping its last direction if the
    command is zero); the obstacle points pass through a simulated sensor
    (noise along each point's ray, growing with distance, then field of
    view and range); the safety filter adjusts the command using the
    visible, noisy points; and the drone moves with the filtered velocity.
    With a sensing delay, the filter receives the snapshot (position and
    visible readings) from delay seconds ago, while the drone still moves
    from its real, current position. The true obstacle never moves; only
    the filter's view of it is imperfect. The drone is assumed to turn
    instantly to face the commanded direction.

    Each step also records which points influenced the filtered velocity.
    The filter reports this only for the points it received, so the mask
    is mapped back onto all M points using the delayed visibility mask
    that selected them.

    Args:
        dt (float): Length of each time step in seconds.
        duration (float): Duration of the flight in seconds.
        pilot (callable): Pilot that takes the current time in seconds and
            returns a commanded velocity (vx, vy) in m/s.
        safety_filter (callable): Filter that takes a commanded velocity,
            a position and the visible obstacle points, and returns a
            tuple (safe velocity in m/s, influence mask over the points
            it received).
        obstacle (np.ndarray): True obstacle points, shape (M, 2), in
            metres.
        noise_seed (int): Seed for the noise random number generator.
            The same seed gives the same noise every run, so results are
            repeatable; change it to try a different noise draw.
            Defaults to 0.
        noise_level (float): Base standard deviation of the sensor's
            distance error, in metres (the spread at distance 0).
            Defaults to 0.
        growth_rate (float): Extra standard deviation per metre of
            distance (unitless; 0.05 means 5% of the distance). Defaults
            to 0 (same spread at every distance). With noise_level and
            growth_rate both 0, there is no noise.
        fov_angle (float): Camera field-of-view angle in degrees. Defaults
            to 360 (sees in every direction).
        fov_range (float): Maximum camera range in metres. Defaults to
            np.inf (unlimited).
        delay (float): Sensing delay in seconds, rounded to a whole number
            of time steps. Defaults to 0 (no delay).
        starting_position (tuple[float, float]): Starting position (x, y)
            in metres. Defaults to (0, 0).

    Returns:
        tuple: A tuple (positions_arr, commanded_velocities_log,
            filtered_velocities_log, time_arr, noisy_obstacle_log,
            seen_mask_log, influence_mask_log):
            positions_arr (np.ndarray): Position of the drone at each time
                step, shape (N, 2), where N is the number of steps, in
                metres.
            commanded_velocities_log (np.ndarray): Velocity commanded by
                the pilot during each step, shape (N - 1, 2), in m/s.
                Row k is the command used to move from position k to
                position k + 1.
            filtered_velocities_log (np.ndarray): Velocity actually used
                after the safety filter, shape (N - 1, 2), in m/s. Row k
                matches row k of commanded_velocities_log.
            time_arr (np.ndarray): Time in seconds at the start of each
                step, shape (N - 1,).
            noisy_obstacle_log (np.ndarray): The full set of noisy
                obstacle points at each step, seen or not, shape
                (N - 1, M, 2), in metres.
            seen_mask_log (np.ndarray): Visibility mask at each step,
                shape (N - 1, M). True where the point was seen.
            influence_mask_log (np.ndarray): Influence mask at each step,
                shape (N - 1, M). True where the point's limit shaped the
                filtered velocity. Points the filter did not receive are
                always False.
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
    # Logs a different array of noisy obstacle positions for each step in time (seen or not). Used for plotting and delay
    noisy_obstacle_log = np.zeros(
        (steps - 1, *obstacle.shape)
    )  # (steps - 1, M, 2), m, (x, y)

    # FOV:
    # Set default camera direction: When velocity is zero, previous camera direction is used. If zero on the first iteration this will be used as there is no previous
    camera_direction = np.array([1, 0])
    # Logs fov mask created in each iteration, stores which points the drone saw at each point in time. Used for plotting and delay
    seen_mask_log = np.zeros(
        (steps - 1, obstacle.shape[0]), dtype=bool
    )  # (steps - 1, M), bool

    # DELAY:
    delay_steps = round(delay / dt)  # seconds to nearest whole number of steps

    # INFLUENCE POINTS:
    # Logs influence mask created in each iteration, stores which points had an effect on the drone's velocity at each point in time. Used only for plotting
    influence_mask_log = np.zeros(
        (steps - 1, obstacle.shape[0]), dtype=bool
    )  # (steps - 1, M), bool

    # Simulate motion through time. Each step computes position[step] from position[step-1]. Initial position is already given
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
        # If commanded speed is non-zero (within some tolerance), camera direction becomes the direction of the velocity.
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
        # Current velocity command, delayed view: position and seen noisy points from delay_steps ago
        filtered_velocity, influence_mask = safety_filter(
            commanded_velocity, delayed_position, delayed_seen_noisy_obstacle_arr
        )

        # INFLUENCE POINTS:
        # Create mask size of all points in obstacle, set to False by default, then change only the points the influence mask found to be True to True.
        # TODO THIS PART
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
