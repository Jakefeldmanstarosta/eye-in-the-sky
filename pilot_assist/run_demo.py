"""Run an example flight and show the plots."""

import numpy as np
from obstacles import polygon
from sim import fly
from visual import plot
from safety_filter import safety_filter
from pilots import (
    straight,
    diagonal,
    forward_then_right
)

poly = polygon((13,-3), (18,2), (16, 8), (14,6), (9,1))

positions_arr, commanded_velocities_log, filtered_velocities_log, time_arr, noisy_obstacle_log, seen_mask_log, influence_mask_log = fly(.1, 10, diagonal, safety_filter, poly, noise_level=0.1, growth_rate=0.05, fov_angle=90, fov_range=10, delay=0.3)

plot(positions_arr, commanded_velocities_log, filtered_velocities_log, time_arr, poly, noisy_obstacle_log, seen_mask_log, influence_mask_log, unseen_points=True, velocity_graphs=True)


