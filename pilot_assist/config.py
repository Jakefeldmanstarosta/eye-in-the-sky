"""Shared constants and conventions for the 2D pilot-assist prototype simulator.

Conventions:
    - All units are SI (m, s, m/s).
    - Body-frame axes follow PX4 FRD: x is forward, y is to the right.
      Plots show y horizontal and x up the screen.
"""

# Radius around each obstacle point the drone will avoid (m)
# Adds margin, so a late or imperfect correction doesn't hit the obstacle
SAFETY_BUFFER_DISTANCE = 1

# Minimum time allowed to reach any point's buffer at the current closing speed (s)
# Closing speed toward each point is capped at (distance to buffer) / this value,
# so the drone slows its speed toward each point as it gets closer
TIME_TO_BUFFER_THRESHOLD = 3

# Spacing between points when building walls (m)
# Must be under 2 * SAFETY_BUFFER_DISTANCE so neighbouring buffers overlap,
# leaving no gaps the drone can fly through. At buffer / 2, the drone visibly wobbles
# around each buffer's radius. The below value gives smooth motion along walls
POINT_SPACING = SAFETY_BUFFER_DISTANCE / 4

# Distances below this are treated as zero (m). Points this close to the drone
# are ignored, since the direction to them is undefined. Due to how floats work
# in python, they will rarely come out as exactly 0, so a direct check is unreliable
EPSILON_DISTANCE = 1e-6

# Tolerance when checking closing speeds against their maximum allowed speeds (m/s)
# Setting a speed exactly to its limit can leave it a hair above due to float rounding
# If that happens, the filter loop could run forever without this
EPSILON_ALLOWED_SPEED = 1e-6

# Speeds below this are treated as zero (m/s)
# Used to decide whether a velocity command has a direction for the camera to face
EPSILON_ZERO_VELOCITY = 1e-6

# Maximum correction passes in the safety filter before giving up and
# just returning zero velocity, which will always satisfy every limit
MAX_FILTER_PASSES = 100
