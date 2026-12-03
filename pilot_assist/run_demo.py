"""Run an example flight and show the plots."""

import numpy as np
from obstacles import polygon
from sim import fly
from visual import plot
from pilots import (
    straight,
    diagonal,
    forward_then_right
)
from safety_filter import safety_filter


poly = polygon(np.array([13,-3]), np.array([18,2]), np.array([16, 8]), np.array([14,6]), np.array([9,1]))

positions_arr, commanded_velocities_log, filtered_velocities_log, time_arr, noisy_obstacle_log, seen_mask_log, influence_mask_log = fly(.1, 10, diagonal, safety_filter, poly, noise_level=0.1, growth_rate=0.05, fov_angle=90, fov_range=10, delay=0.3)

plot(positions_arr, commanded_velocities_log, filtered_velocities_log, time_arr, poly, noisy_obstacle_log, seen_mask_log, influence_mask_log, unseen_points=True, velocity_graphs=True)


#test_animation(positions, commanded_velocities, filtered_velocities, time_arr, poly, noisy_obstacle_array, fov_mask_log, influence_mask_log, False, True)


