"""Run an example flight and animate it."""

import obstacles
import pilots
import safety_filter
import sim
import visual

# Perfect sensor: fly's defaults (no noise, 360 degree view, infinite range, no delay)
IDEAL = {}
# Imperfect sensor, roughly like a real depth camera
# TRY: tweak these values (e.g. a wider fov_angle or a longer delay)
REALISTIC = {
    "noise_level": 0.1,  # m
    "growth_rate": 0.05,  # unitless
    "fov_angle": 90,  # degrees
    "fov_range": 10,  # m
    "delay": 0.3,  # s
}

if __name__ == "__main__":
    # TRY: change SAFETY_BUFFER_DISTANCE or TIME_TO_BUFFER_THRESHOLD in config.py

    # TRY: your own polygon vertices, each (x,y) in metres (x forward, y right)
    obstacle = obstacles.polygon((5, -2.5), (15, -2.5), (15, 5))

    # TRY: a smaller dt (time step in s) for finer steps, but slower to run and save
    # TRY: a longer duration (s) if the drone hasn't cleared the obstacle yet
    # TRY: swap out the pilot (pilots.diagonal, pilots.forward_then_right)
    # TRY: a different noise_seed for a new random noise pattern
    # TRY: a different starting_position (x,y) in metres
    # TRY: IDEAL instead of REALISTIC
    log = sim.fly(
        dt=0.1,
        duration=23,
        pilot=pilots.straight,
        safety_filter=safety_filter.safety_filter,
        obstacle=obstacle,
        noise_seed=0,
        starting_position=(0, 0),
        **REALISTIC,
    )

    # TRY: unseen_points=True to also show the readings outside the camera's view
    # TRY: velocity_graphs=False to show only the position panels
    # TRY: a different playback_speed (1 is real time)
    # TRY: set save_path to save a GIF of the animation instead of displaying it
    # Saving renders every frame and can take a minute or more, with no window shown
    # It's not frozen, it's just rendering
    visual.animation(
        log=log,
        unseen_points=False,
        velocity_graphs=True,
        playback_speed=3,
        save_path=None,
    )

    # TRY: static plot of the entire flight (uncomment to use)
    # If the animation runs too, this opens after its window is closed
    # visual.plot(
    #     log=log,
    #     unseen_points=True,
    #     velocity_graphs=True,
    # )
