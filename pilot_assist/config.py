"""Shared constants and conventions for the 2D pilot-assist toy simulator."""

# CONVENTIONS:
# All units are given in SI units (m, s, m/s, etc).
# Coordinate system is flipped from standard cartesian to match drone convention. X-direction is forward, Y-direction is to the right.

# CONSTANTS:
# Radius around obstacle that drone avoids instead of obstacle. Gives buffer in the event the avoidance fails. Drone still won't collide with obstacle.
SAFETY_BUFFER_DISTANCE = 1

# Threshold for the minimum time allowed to reach buffer. Drone will adjust velocity to maintain this. 
# This allows the drone to maintain a safe velocity adn therefore a safe distance from the buffer (which in itself is a safe distance from the obstacle).
TIME_TO_BUFFER_THRESHOLD = 3

# Distance between points when drawing walls. 
  # The very max distance between points is actually safety buffer * 2, at this size the safety radiuses touch at a single point. This is a constant set globally
    # At safety buffer / 2, the circular buffer zones are very apparent, the drone oscillates around them. The more points created the smoother the motion. 
    # Calculation ensures points are spaced so that drone cannot fly between.
POINT_SPACING = (SAFETY_BUFFER_DISTANCE / 4)

# Threshold to determine if drone is at the same position as the obstacle
# Checking if distance is 0 isn't good because python can give a really small float instaed of 0. This ensures really small float ~ 0 for this purpose.
EPSILON_DISTANCE = 1e-6

# Tolerance for safety filter. When setting the speed to the max allowed speed towards a certain point flaot, sometimes the float comes out slightly higher than the original float. Some tolerance is required
EPSILON_ALLOWED_SPEED = 1e-6

# Tolerance for checking zero velocity. Due to Python's way of handling floats, zero velocity may come as components with floats slightly above 0.
# Consider velocity component less than this epsilon to be zero.
EPSILON_ZERO_VELOCITY = 1e-6

MAX_FILTER_PASSES = 100