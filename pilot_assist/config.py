"""Shared constants and conventions for the 2D pilot-assist toy simulator.

Conventions:
    - All units are SI (m, s, m/s).
    - Body-frame axes follow PX4 FRD: x is forward, y is to the right.
      Plots show y horizontal and x up the screen.
"""

# Radius around each obstacle point that the drone treats as off-limits (m).
# Extra margin, so a late or imperfect correction still doesn't hit the obstacle
SAFETY_BUFFER_DISTANCE = 1

# Minimum time allowed to reach any point's buffer at the current closing speed (s).
# Closing speed toward each point is capped at (distance to buffer) / this value,
# so the drone slows smoothly as it nears an obstacle. Larger is more cautious
TIME_TO_BUFFER_THRESHOLD = 3

# Spacing between points when building walls (m).
# Must be under 2 * SAFETY_BUFFER_DISTANCE so neighbouring buffers overlap and
# leave no gaps. At buffer / 2 the drone visibly wobbles around each point's
# buffer; buffer / 4 gives smooth motion along walls
POINT_SPACING = SAFETY_BUFFER_DISTANCE / 4

# Distances below this are treated as zero (m).
# Points this close to the drone are skipped, since the direction to them is
# undefined. Floats rarely come out exactly 0, so an exact check isn't reliable
EPSILON_DISTANCE = 1e-6

# Tolerance when checking closing speeds against their limits (m/s).
# Setting a speed exactly to its limit can leave it a hair above due to float
# rounding; without this, the filter loop could run forever
EPSILON_ALLOWED_SPEED = 1e-6

# Speeds below this are treated as zero (m/s).
# Used to decide whether a command has a direction for the camera to face
EPSILON_ZERO_VELOCITY = 1e-6

# Maximum correction passes in the safety filter before giving up and
# returning zero velocity, which always satisfies every limit
MAX_FILTER_PASSES = 100