"""Example pilot inputs: functions mapping time to a commanded velocity."""

import numpy as np


def straight(time):
    """Fly straight forward at 2 m/s; ignores time.

    Args:
        time (float): Current time in seconds.

    Returns:
        np.ndarray: Commanded velocity (vx, vy) in m/s, shape (2,).
    """
    velocity = np.array([2, 0])
    return velocity


def diagonal(time):
    """Fly diagonally forward and right at (2, 1) m/s; ignores time.

    Args:
        time (float): Current time in seconds.

    Returns:
        np.ndarray: Commanded velocity (vx, vy) in m/s, shape (2,).
    """
    velocity = np.array([2, 1])
    return velocity


def forward_then_right(time):
    """Fly forward at 1 m/s for 5 s, then right at 1 m/s.

    Args:
        time (float): Current time in seconds.

    Returns:
        np.ndarray: Commanded velocity (vx, vy) in m/s, shape (2,).
    """
    if time < 5:
        velocity = np.array([1, 0])
    else:
        velocity = np.array([0, 1])
    return velocity
