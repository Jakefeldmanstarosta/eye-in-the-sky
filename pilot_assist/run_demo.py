"""Run an example flight and show the plots."""

from obstacles import polygon
from pilots import straight
from safety_filter import safety_filter
from sim import fly
from visual import (
    plot,
    animation,
)

# Perfect sensor: fly's defaults (no noise, 360 degree view, infinite range, no delay)
IDEAL = {}
REALISTIC = {
    "noise_level": 0.1,
    "growth_rate": 0.05,
    "fov_angle": 90,
    "fov_range": 10,
    "delay": 0.3,
}

if __name__ == "__main__":
    poly = polygon((5, -2.5), (15, -2.5), (15, 5))

    (
        positions_arr,
        commanded_velocities_log,
        filtered_velocities_log,
        time_arr,
        noisy_obstacle_log,
        seen_mask_log,
        influence_mask_log,
    ) = fly(
        dt=0.1,
        duration=23,
        pilot=straight,
        safety_filter=safety_filter,
        obstacle=poly,
        **REALISTIC,
    )
    # TODO CAN FLY OUTPUT A TUPLE TO PLUG INTO THIS INSTEAD OF EVREY VALUE EXPLIITTLY WRITTEN OUT

    plot(
        positions_arr=positions_arr,
        commanded_velocities_log=commanded_velocities_log,
        filtered_velocities_log=filtered_velocities_log,
        time_arr=time_arr,
        real_obstacle=poly,
        noisy_obstacle=noisy_obstacle_log,
        seen_mask_log=seen_mask_log,
        influence_mask_log=influence_mask_log,
        unseen_points=True,
        velocity_graphs=True,
    )

    animation(
        positions_arr=positions_arr,
        commanded_velocities_log=commanded_velocities_log,
        filtered_velocities_log=filtered_velocities_log,
        time_arr=time_arr,
        real_obstacle=poly,
        noisy_obstacle=noisy_obstacle_log,
        seen_mask_log=seen_mask_log,
        influence_mask_log=influence_mask_log,
        unseen_points=True,
        velocity_graphs=True,
        playback_speed=3,
        save_path="/Users/carmelopapazoglou/Downloads/flight1.gif",
    )
