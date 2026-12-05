"""Run an example flight and animate it."""

from obstacles import polygon
from safety_filter import safety_filter
from sim import fly
from pilots import straight, diagonal, forward_then_right
from visual import animation, plot

# Perfect sensor: fly's defaults (no noise, 360 degree view, infinite range, no delay)
IDEAL = {}
# Realistic sensor
REALISTIC = {
    "noise_level": 0.1,
    "growth_rate": 0.05,
    "fov_angle": 90,
    "fov_range": 10,
    "delay": 0.3,
}

if __name__ == "__main__":
    obstacle = polygon((5, -2.5), (15, -2.5), (15, 5))

    log = fly(
        dt=0.1,
        duration=23,
        pilot=straight,
        safety_filter=safety_filter,
        obstacle=obstacle,
        **REALISTIC,
    )

    plot(
        log=log,
        real_obstacle=obstacle,
        unseen_points=True,
        velocity_graphs=True,
    )

    animation(
        log=log,
        real_obstacle=polygon,
        unseen_points=True,
        velocity_graphs=True,
        playback_speed=3,
        save_path=None,
    )
