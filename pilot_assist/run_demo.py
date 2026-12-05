"""Run an example flight and animate it."""

import obstacles
import pilots
import safety_filter
import sim
import visual

# Perfect sensor: fly's defaults (no noise, 360 degree view, infinite range, no delay)
IDEAL = {}
# Imperfect sensor, roughly like a real depth camera
REALISTIC = {
    "noise_level": 0.1,
    "growth_rate": 0.05,
    "fov_angle": 90,
    "fov_range": 10,
    "delay": 0.3,
}

if __name__ == "__main__":
    # TRY: Swap out the pilot (pilots.diagonal, pilots.forward_then_right)
    # TRY: IDEAL instead of REALISTIC
    # TRY: Your own polygon corners
    obstacle = obstacles.polygon((5, -2.5), (15, -2.5), (15, 5))

    log = sim.fly(
        dt=0.1,
        duration=23,
        pilot=pilots.straight,
        safety_filter=safety_filter.safety_filter,
        obstacle=obstacle,
        **REALISTIC,
    )

    # Static plot of the entire flight
    # Uncomment to use
    # visual.plot(
    #     log=log,
    #     real_obstacle=obstacle,
    #     unseen_points=True,
    #     velocity_graphs=True,
    # )

    # Set save_path to save a GIF of the animation locally instead of displaying it
    # Saving renders every frame and can take a minute or more, with no window shown
    # It's not frozen, it's just rendering
    visual.animation(
        log=log,
        real_obstacle=obstacle,
        unseen_points=False,
        velocity_graphs=True,
        playback_speed=3,
        save_path="/Users/carmelopapazoglou/Downloads/demo.mp4",
    )
