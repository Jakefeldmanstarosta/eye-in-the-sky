import numpy as np
import matplotlib.pyplot as plt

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
POINT_SPACING = (SAFETY_BUFFER_DISTANCE / 4)

# Threshold to determine if drone is at the same position as the obstacle
# Checking if distance is 0 isn't good because python can give a really small float instaed of 0. This ensures really small float ~ 0 for this purpose.
EPSILON_DISTANCE = 1e-6

# Tolerance for safety filter. When setting the speed to the max allowed speed towards a certain point flaot, sometimes the float comes out slightly higher than the original float. Some tolerance is required
EPSILON_ALLOWED_SPEED = 1e-6

# Tolerance for checking zero velocity. Due to Python's way of handling floats, zero velocity may come as components with floats slightly above 0.
# Consider velocity component less than this epsilon to be zero.
EPISLON_ZERO_VELOCITY = 1e-6

# OBSTACLE FUNCTIONS:
# BUILD WALLS:
def build_wall(start_pos, end_pos):
    """Build a wall as a row of evenly spaced obstacle points.

    Points are spaced no more than SAFETY_BUFFER_DISTANCE apart, so the
    buffers around neighbouring points overlap and the drone can't slip
    between them. Both the start and end positions are included.

    Args:
        start_pos (np.ndarray): Start of the wall (x, y) in metres,
            shape (2,).
        end_pos (np.ndarray): End of the wall (x, y) in metres, shape (2,).

    Returns:
        np.ndarray: Points along the wall, shape (M, 2), where M is the
            number of points. Each row is (x, y) in metres.
    """
    # Calculate the length of the wall by taking the norm of the displacement of the start and end position. Used to calculate the number of points required
    wall_length = np.linalg.norm(end_pos - start_pos)
    # Calculate number of points required so that there is no way the drone can fly bewtween points based on the set safety buffer distance.
    # If the points are spaced out too far, and their safety buffers don't touch, the drone can think it can fly through the 'wall' of points.
    # Distance between points = length of wall / # of gaps between points. # of gaps = # of points - 1. If the distance between points is to be constant, the formula is;
    # # of points = (length / distance between points) + 1. This can result in a decimal so it gets rounded up and made an integer to feed into numpy.
    # The very max distance between points is actually safety buffer * 2, at this size the safety radiuses touch at a single point. This is a constant set globally
    # At safety buffer / 2, the circular buffer zones are very apparent, the drone oscillates around them. The more points created the smoother the motion. 
    num_of_points = int(np.ceil((wall_length / (POINT_SPACING) + 1)))

    # Create an array of points from start to end position, with the number of points equal to above calculation.Then return it.
    wall_arr = np.linspace(start_pos, end_pos, num_of_points)
    return wall_arr

# BUILD BOX:
def build_box(corner1, corner2, corner3, corner4):
    """Build a four-sided obstacle (box) as a set of evenly spaced points.

    The corners must be given in order around the box, either clockwise or
    counter-clockwise, so that each corner shares a side with the next.
    A wall is built between each consecutive pair of corners, and from the
    last corner back to the first to close the shape. Corner points appear
    twice (once at the end of one wall and once at the start of the next),
    which does not affect the safety filter.

    Args:
        corner1 (np.ndarray): First corner (x, y) in metres, shape (2,).
        corner2 (np.ndarray): Second corner (x, y) in metres, shape (2,).
        corner3 (np.ndarray): Third corner (x, y) in metres, shape (2,).
        corner4 (np.ndarray): Fourth corner (x, y) in metres, shape (2,).

    Returns:
        np.ndarray: Points around the perimeter of the box, shape (M, 2),
            where M is the total number of points. Each row is (x, y) in
            metres, ordered around the perimeter.
    """
    # Create each side of the box as a wall using the build_wall() function, using the corners as start and end positions.
    side_1_arr = build_wall(corner1, corner2)
    side_2_arr = build_wall(corner2, corner3)
    side_3_arr = build_wall(corner3, corner4)
    side_4_arr = build_wall(corner4, corner1)

    # Combine all the side arrays into one box array.
    box_arr = np.concatenate((side_1_arr, side_2_arr, side_3_arr, side_4_arr))
    return box_arr

# BUILD POLYGON
def polygon(*points):
    """Build a closed polygon obstacle from any number of corner points.

    Corners are joined in the order given, and the last corner is joined
    back to the first to close the shape. Each side is built with
    build_wall, so the points along each side have the same spacing as a
    wall. Corners are shared by adjacent sides, so each corner point
    appears twice in the result; this has no effect on the filter.

    Args:
        *points (np.ndarray): Corner points in order around the perimeter
            (clockwise or anticlockwise), each shape (2,) as (x, y) in
            metres. At least 3 are needed for a closed shape.

    Returns:
        np.ndarray: Obstacle points around the whole perimeter, shape
            (M, 2), in metres.
    """
    # Create an empty list to fill the side numpy arrays into.
    sides_arr = []
    # Loop as many times as arguments passed.
    for index in range(len(points)):
        # Create a side with the build wall function, using the current point and the next point in the argument list with 'index' as the index.
        # Use mod number of points so that when it gets to the last point, instead of going out of range, it loop back to the first point, and closes the polygon.
        side_arr = build_wall(points[index % len(points)], points[(index+1) % len(points)])
        # After each side is created, append it to the python list of numpy arrays.
        sides_arr.append(side_arr)
    # Concatinate all side arrays into one big array of points on the polygon and return it.
    polygon_arr = np.concatenate(sides_arr)
    return polygon_arr


# PILOT FUNCTIONS: 
# These functions serve as the pilot input. Instead of giving an array of velocity commands, which isn't realistic as pilots give commands in real time,
# not a preset list of commands, these functions mimick the piilot giving commands in real time. 
def forward_then_right(time):
    if time < 5:
        velocity = np.array([1,0])
    else:
        velocity = np.array([0,1])
    return velocity

def straight(time):
    velocity = np.array([2,0])
    return velocity

def diagonal(time):
    velocity = np.array([2,1])
    return velocity


# COMPUTE DISTANCES:
def get_distances(obstacle, position):
    """Compute the displacement and distance from the drone to each obstacle point.

    The displacement vectors are returned as well as the distances, so
    callers can normalize them into unit directions when they need to,
    after any checks for points too close to the drone.

    Args:
        obstacle (np.ndarray): Obstacle points, shape (M, 2). Each row is
            (x, y) in metres.
        position (np.ndarray): Drone position (x, y) in metres, shape (2,).

    Returns:
        tuple: A tuple (d_obstacle_arr, distance_obstacle_arr):
            d_obstacle_arr (np.ndarray): Displacement vectors from the
                drone to each point, shape (M, 2), in metres.
            distance_obstacle_arr (np.ndarray): Euclidean distance from
                the drone to each point, shape (M,), in metres.
    """
    # Array of displacement vectors from the drone to each point on the obstacle.
    d_obstacle_arr = obstacle - position
    # Array of the euclidean distances from drone to each point on the obstacle, obtained from from displacement vector array_obstacle_arr. 
    # Obtained by taking the norm of each displacement vector (axis=-1 gives an array of norms of the vectors in the displacement array, without it it gives a norm of the entire array).
    distance_obstacle_arr = np.linalg.norm(d_obstacle_arr, axis=-1)
    return d_obstacle_arr, distance_obstacle_arr


# REALISM FUNCTIONS:
def add_noise(obstacle, position, std_dev, growth_rate, rng):
    """Simulate depth-sensor noise by moving obstacle points along their rays.

    Each point is pushed nearer to or farther from the drone along its own
    ray (the line from the drone to that point), by a random distance
    error drawn from a normal distribution with mean 0. Each point has its
    own ray, regardless of where the camera faces.

    Sideways (perpendicular) error is assumed to be zero: like a depth
    camera, the direction to each point is treated as known exactly, and
    only the measured distance is wrong. Real sensors have a small
    sideways error too, which this ignores.

    The spread grows with distance, so far points are less precise:
    sigma_i = std_dev + growth_rate * d_i, where d_i is the true distance
    to point i. A growth_rate of 0 gives the same spread at every
    distance; std_dev and growth_rate both 0 return the points unchanged.

    Call this once per time step with the same generator, so each step
    gets fresh noise while the whole run stays repeatable from the seed.

    Args:
        obstacle (np.ndarray): True obstacle points, shape (M, 2). Each
            row is (x, y) in metres.
        position (np.ndarray): Current drone position (x, y) in metres,
            shape (2,).
        std_dev (float): Base standard deviation of the distance error in
            metres, the spread at distance 0.
        growth_rate (float): Extra standard deviation per metre of
            distance (unitless; 0.05 means 5% of the distance).
        rng (np.random.Generator): Random number generator to draw the
            noise from. Created once per run, not inside this function.

    Returns:
        np.ndarray: Noisy obstacle points, shape (M, 2), in metres.
    """
    # Array of displacement vectors and euclidean distances from the drone to each point on the obstacle. Uses get_distance function.
    d_obstacle_arr, distance_obstacle_arr = get_distances(obstacle, position)
    # Array of normalized displacement vectors using the norms just calculated to get the unit vectors pointing in the directions of each point on the obstacle.
    # Increase shape of array distance_obstacle_arr from (x,) to (x,1), so that division is allowed to happen.
    d_hat_arr = d_obstacle_arr / distance_obstacle_arr[:, np.newaxis]
    
    # Consider distances. Further away from the object the noise should be greater, so the standard deviation should be higher. Use equation s_i = s_0 + k * d_i. 
    # s_i is the standard deviation for a given point. s_0 is the baseline standard deviation set when calling the function. This is the standard deviation at distance = 0.
    # k is the growth factor, a percentage of the distance to a given point that gets added to the baseline, making the standard deviation greater the further away the drone is from the obstacle point.
    # d_i is the distance to the given point. This creates an array of standard deviations to all points, with points further away having greater standard deviations. 
    std_dev_arr = std_dev + (growth_rate * distance_obstacle_arr)

    # Create array of with number of rows same as number of rows for obstacle array (one for each point) of offsets to simulate noise. Use the above standard deviation array as scale.
    noise = rng.normal(loc=0, scale=std_dev_arr, size=obstacle.shape[0])

    # To make this realistic, only apply the offset in the direction of the drone's ray (only in the direction towards the obstacle, no sideways, this simulates the noise expected from a depth model)
    ray_direction_noise = noise[:,np.newaxis] * d_hat_arr
    
    # Add the offsets to all points on the obstacle to simulate a noisy obstacle and return it
    noisy_obstacle = obstacle + ray_direction_noise

    return noisy_obstacle

def add_fov(obstacle, position, camera_direction, fov_angle, fov_range):
    """Determine which obstacle points the camera can see.

    A point is visible if it lies within the camera's field-of-view angle,
    centred on the camera direction, and within the camera's range. The
    angle check uses the dot product of each point's unit direction with
    the camera direction: a point is inside the field of view when
    d . c >= cos(fov_angle / 2). A field of view of 360 degrees or more
    skips the angle check entirely, so every direction is visible; the
    range limit still applies.

    Returns a boolean mask rather than the visible points themselves, so
    the caller can log the full set of points (a fixed size every step)
    alongside the mask, and pass only the visible points to the filter.
    No occlusion is modelled: points hidden behind other surfaces still
    count as visible if they are within the angle and range.

    Args:
        obstacle (np.ndarray): Obstacle points as measured by the sensor
            (already noisy, if noise is on), shape (M, 2), in metres.
        position (np.ndarray): Current drone position (x, y) in metres,
            shape (2,).
        camera_direction (np.ndarray): Unit vector the camera faces,
            shape (2,).
        fov_angle (float): Total field-of-view angle in degrees. 360 or
            more means the camera sees in every direction.
        fov_range (float): Maximum distance the camera can see, in
            metres. np.inf means unlimited.

    Returns:
        np.ndarray: Boolean mask of shape (M,). True where the point is
            visible, False where it is not.
    """
    # Array of displacement vectors and euclidean distances from the drone to each point on the obstacle. Uses get_distance function
    d_obstacle_arr, distance_obstacle_arr = get_distances(obstacle, position)

    # Checks to see if fov angle is less than 360. If it is greater than or equal to 360, the default value, it stops caring about angle entirely, and only filters by range.
    # Allowing a 360 to be passed can result in situation where the threshold becomes cos(180) = -1. dot product could come out slighlty lower at -1.00...01. 
    # This puts it below the threshold and it won't be seen. While this can happen on the boundary of any fov, the point of 360 is to see all points, so this ensures that.
    if fov_angle < 360:
        # Array of normalized displacement vectors using the norms just calculated to get the unit vectors pointing in the directions of each point on the obstacle.
        # Increase shape of array distance_obstacle_arr from (x,) to (x,1), so that division is allowed to happen.
        # Placed inside this if statement away from the displacement and distance calculations because the else statement (angle >= 360) doesn't need d_hats (as it doesn't care about angles).
        d_hat_arr = d_obstacle_arr / distance_obstacle_arr[:, np.newaxis]

        # Convert the passed fov range from degrees to radians. 
        fov_rad = np.deg2rad(fov_angle)

        # Matric-vector multiplication to get dot product of direction vector for each point and camera direction.
        d_hat_c_multiplication = d_hat_arr @ camera_direction

        # Now get a boolean mask of the points in the fov. True if they are in it, False if not. 
        # The fov angle spans both sides of the camera direction vector, so each side of the camera direction vector gets half the fov angle.
        # d dot c = |d||c|cos(theta), d and c are unit vectors, so d dot c = cos(theta). If theta is the angle between the camera direction and the obstacle direction,
        # the maximum amount theta can be is FOV angle /2 (fov on one side). Therefore the only points valid (in the fov angle) are points where d dot c >= cos(FOV angle / 2)
        # We also check if the point is within range of the fov range. This is a simple check.
        points_in_view = (d_hat_c_multiplication >= np.cos(fov_rad/2)) & (distance_obstacle_arr <= fov_range)

        # Note that the actual object array wasn't changed. This function keeps it unchanged, but returns a mask specifying which points are in the range and what points are not.
        # This is done so that a log of points the drone sees can be made for plotting. If the object array was to be shrunk here, it would have a different size every iteration (step in time),
        # as the drone sees more or less points as it moves, and different sized arrays can not be put into one larger array of a higher dimension, they have to have the same shape.
        # To solve this, the points not in the fov get filtered out in the loop in fly before hitting the safety filter call, so the safety filter gets only the points IN THE FOV, 
        # but the log only recieves the raw noisy obstacle array, including points that aren't in the fov.
        # fov masks are then kept in their own log, a mask for each step in time and returned in the function alongside the noisy obstacle array. 
        # Then the plot function deals with removing the ones that weren't actually seen by the drone so they aren't displayed in the plot. 
        # If it weren't for plotting, the noisy obstacle array can be filtered right here with the mask and returned filtered for the safety filter to receive.
        
        # Return the mask.
        return points_in_view
    else:
        # If fov is set to 360 (or above), all points within the range should be shown regardless of angle. 
        # The mask now only checks if the points are within range.
        points_in_view = (distance_obstacle_arr <= fov_range)
        return points_in_view

def add_delay(positions_arr, obstacle_log, mask_log, delay_steps, step):
    """Return the drone's view of the world from delay_steps steps ago.

    Simulates sensing delay: the safety filter receives the snapshot that
    was captured delay_steps steps in the past, made up of the drone's
    position at that moment and the visible obstacle readings measured
    from there. The drone itself still moves from its real, current
    position, so the filter acts on slightly out-of-date relative distances.

    The visibility mask used to select the points is returned as well, so
    the caller can map anything the filter computes per point (such as the
    influence mask) back onto the full set of obstacle points.

    The delayed index is clamped at 0, so for the first delay_steps steps
    (before that much history exists) the first snapshot is used, as if
    the drone had been hovering at its starting position. Clamping also
    prevents negative indices, which would wrap around to the unfilled end
    of the arrays.

    Args:
        positions_arr (np.ndarray): Drone positions so far, shape (N, 2),
            in metres.
        obstacle_log (np.ndarray): Noisy obstacle readings at each step,
            shape (N - 1, M, 2), in metres. Must already contain the
            current step's readings.
        mask_log (np.ndarray): Visibility mask at each step, shape
            (N - 1, M). Must already contain the current step's mask.
        delay_steps (int): Sensing delay as a whole number of time steps.
            0 means no delay.
        step (int): Current loop step, starting at 1.

    Returns:
        tuple: A tuple (delayed_position, delayed_visible_points,
            delayed_mask):
            delayed_position (np.ndarray): Drone position at the delayed
                step, shape (2,), in metres.
            delayed_visible_points (np.ndarray): Obstacle readings that
                were visible at the delayed step, shape (K, 2), in metres,
                where K is the number of True entries in delayed_mask.
            delayed_mask (np.ndarray): Visibility mask used to select
                those points, shape (M,).
    """
    # Calculate the delayed index to use based on delay_steps argument, and the fact that steps starts at 1, not 0 (hence step - 1 to start at the first element in the logs).
    delay_index = (step - 1) - delay_steps
    # Get delayed position by getting the position from the positions array at the delayed index. 
    # If the delay is longer than the steps so far, so delay_index is negative, takes the first position instead of going negative (index 0)
    delayed_position = positions_arr[max(0,delay_index)]
    # Get delayed obstacle array using same method as position
    delayed_obstacle_arr = obstacle_log[max(0,delay_index)]
    # Get delayed mark array using same method as the above two delayed values.
    delayed_mask_arr = mask_log[max(0,delay_index)]
    # The delayed obstacle array contains the noisy points from delay_steps steps ago, but includes all points regardless of fov.
    # The delayed mask array contains True or False values whether the point was in the fov or not. The mask is then used to filter out the points that were not in the fov
    delayed_fov_obstacle_arr = delayed_obstacle_arr[delayed_mask_arr]
    # Ultimately the delayed position and delayed obstacle array only containing points in the drones fov are returned
    return delayed_position, delayed_fov_obstacle_arr, delayed_mask_arr


# SAFETY FILTER:
def safety_filter(commanded_velocity, position, obstacle):
    """Limit the commanded velocity so the drone stays out of every safety buffer.

    Each obstacle point sets a limit on how fast the drone may move toward
    it: (distance to its buffer) / TIME_TO_BUFFER_THRESHOLD, and never below
    zero. Inside a point's buffer the limit is zero, so the drone cannot get
    any closer to it (freeze); sideways and backwards motion are allowed.

    Starting from the commanded velocity, the most-violated limit is fixed
    by removing the excess speed toward that point, then every point is
    checked again. This repeats until no limit is exceeded. Only motion
    toward obstacle points is ever reduced, so the result is never faster
    than the command. If no safe velocity is found within the pass limit,
    zero velocity is returned, which satisfies every limit.

    Also returns an influence mask marking the points that shaped the
    result: those whose limit the final velocity sits on (speed toward
    the point >= allowed - EPSILON_ALLOWED_SPEED). Removing any of these
    points would change the result; removing any other point would not.
    Points that were violated by the command but fixed for free when
    another point was fixed are not marked. The mask is all False when no
    adjustment was needed, and also when the pass limit was hit.

    Points within EPSILON_DISTANCE of the drone are skipped, since the
    direction to them is undefined; they are never marked as influential.

    Args:
        commanded_velocity (np.ndarray): Velocity (vx, vy) commanded by the
            pilot in m/s, shape (2,).
        position (np.ndarray): Current drone position (x, y) in metres,
            shape (2,).
        obstacle (np.ndarray): Obstacle points, shape (K, 2). Each row is
            (x, y) in metres.

    Returns:
        tuple: A tuple (safe_velocity, influence_mask):
            safe_velocity (np.ndarray): Safe velocity (vx, vy) in m/s,
                shape (2,). Equal to the commanded velocity if no
                adjustment was needed.
            influence_mask (np.ndarray): Boolean mask of shape (K,), one
                entry per point received. True where the point's limit
                shaped the safe velocity.
    """
    # DISTANCE CALCULATIONS:
    # Array of displacement vectors and euclidean distances from the drone to each point on the obstacle. Uses get_distance function.
    d_obstacle_arr, distance_obstacle_arr = get_distances(obstacle, position)
    # Check if object is outside all the points. Returns a boolean mask, one element for each point on the obstacles.
    # True for outside the object, and False in the event the drone is at the same position (or within EPSILON_DISTANCE) of each point.
    # The points the drone is inside are then removed from the above arrays and any further calculations. This is a design choice. Instead of throwing away the entire filter, it just
    # ignores the point the drone is currently in, giving control to the pilot to get out of the situation, while keeping in mind all other points to avoid making the situation worse.
    outside_object = distance_obstacle_arr > EPSILON_DISTANCE
    # Only keeps elements that outside_object array said were True.
    d_obstacle_arr = d_obstacle_arr[outside_object]
    distance_obstacle_arr = distance_obstacle_arr[outside_object]
    # Array of normalized displacement vectors using the norms just calculated to get the unit vectors pointing in the directions of each point on the obstacle.
    # Increase shape of array distance_obstacle_arr from (x,) to (x,1), so that division is allowed to happen.
    d_hat_arr = d_obstacle_arr / distance_obstacle_arr[:, np.newaxis]

    # PARALLEL SPEED CALCULATIONS:
    # Array of magnitudes of the velocities parallel to the direction of each point on the obstacle. 
    # This is obtained for a single point by taking the dot product of the commanded velocity and direction of the obstacle unit vector.
    # With an array (matrix) of direction vectors (each row is a direction to a point), matrix-vector multiplication essentially does dot product on each row vector in the matrix.
    # Matrix-vector mulitplication of the direction vector array and the commanded velocity is done to get an array with each element corresponding to the parallel speed towards each point.
    speed_par_arr = d_hat_arr @ commanded_velocity

    # FUTURE COLLISION CHECK:
    # Check if the velocity has a component towards any of the points on the obstacle. This is done by checking the sign of the dot products (each element in speed_par_arr).
    # If parallel speed towards all points are <= 0, there is no component of the commanded velocity towards any of the points on the obstacle, therefore no need to filter.
    # Returns the commanded velocity unchanged before any further calculations.
    # Also return a boolean mask of all False showing which points had effect on the drone. Used to plot which points had effect. All False since none did. Bigger explination on this under the loop.
    if np.all(speed_par_arr <= 0):
        return commanded_velocity, np.zeros(obstacle.shape[0], dtype=bool)

    # IF THERE IS SOME COMPONENT OF VELOCITY TOWARDS A POINT:
    # CREATE SAFETY BUFFERS:
    # Create a buffer around every point on the obstacle (of size SAFETY_BUFFER_DISTANCE) and get the distances to each one. This creates a safe zone in the event that the drone fails to adjust in time
    # Instead of colliding with the obstacle, it will enter the safety buffer in the even of failure avoiding collision with the obstacle.
    # This array will now be used in calculations instead of the array of distances directly to the point.       
    distance_buffer_arr = distance_obstacle_arr - SAFETY_BUFFER_DISTANCE

    # FILTER VECLOCITY:
    # Orignally when only one point was considered at a time (closest point), the point was considered ONLY IF it was within some threshold of time until it reaches the buffer.
    # Now that all points are considered at once, caluclations have to be done on all points regardless of the time to buffer. 
    # This is because after the velocity gets adjusted by the filter, these points need to be checked again as a previosuly safe point could no longer be safe.

    # Create an array of maximum allowed parallel speeds towards each buffer to ensure that the time until the drone would reach that buffer using only the parallel velocity stays under the threshold.
    # The allowed speed is calculated using v = d/t, d being the constant threshold, and d being the distance to the buffer for each point.
    # In the event that the drone ends up inside one of the buffers, its necessary to cut of ALL parallel speed towards it, and only allow perpendicular or opposite motion relative to it.
    # If the drone is inside the buffer, and is moving towards the obstacle, the parallel speed towards the buffer which is calculated here will be negative. In the event the parallel speed is negative,
    # The max allowed speed will be inputted as 0 instead due to the maximum function. This way if inside the buffer, all parallel speed is cut off, and if outside, a maximum is given based on the threshold.
    # Setting it to zero and not pushing it away is a design choice to keep the pilot mostly in control.
    allowed_speed_par_arr = np.maximum(0, distance_buffer_arr / TIME_TO_BUFFER_THRESHOLD)

    # OPTIMIZATION:
    # There now exists an array of maximum allowed speeds for all points. The function receieves a commanded velocity. The commanded velocity needs to be adjusted so that it fits the maximum allowed
    # parallel speeds of ALL points at once. The following is a way to find a velcoty that is close enough to the commanded velocity but also obeys all maximum parallel speed rules for all points.

    # Start by setting filtered_commanded_velocity to the original commanded velcoity. (.copy() is used so that changing the filtered velocity doesn't accidently change the commanded velocity.
    filtered_commanded_velocity = commanded_velocity.copy()
    # Create a counter for number of loops the solver has gone through. This is used to stop the loop from running 'forever' in the event it can't find an optimal solution.
    num_of_loops = 0
    # The loop checks if all elements in the parallel speed array are greater than the respective elements in the max allowed speeds array.
    # If there are speeds greater than the maximum they are allowed for their respective point, the loop will continue running until all speeds towards all points obey the maximum allowed.
    # A tolerance (EPSILON_ALLOWED_SPEED) is added to the allowed speeds since the loop sets speed array values equal to the floats in allowed speeds, 
    # which due to the way Python handles floats may come out slightly higher, causing the loop to never end since some the actual speeds may always be a hair higher than the maximum allowed.
    while (speed_par_arr > allowed_speed_par_arr + EPSILON_ALLOWED_SPEED).any():
        # Starts by getting an array of this differences between the actual speed and the allowed speed. 
        # This is used to identify the elements of actual and allowed corresponding to the same point with the greatest difference, which the opitmizer will adjust the velocity to satisfy first.
        # If the largest difference isn't first satisfied, it will always have to adjust more than once since that will always need satisfying.
        # If it starts by doing the largest difference first hopefully that is enough to satisfy all points and it only need to loop once. 
        diff_speed_vs_allowed = speed_par_arr - allowed_speed_par_arr
    
        # Argmax function returns the index of the elements in actual vs allowed speed arrays corresponding to the same point with the greatest difference.
        greatest_diff_index = np.argmax(diff_speed_vs_allowed)

        # CURRENT VELOCITY CALCULATIONS
        # Find the current speed of the point with the greatest difference between actual and allowed speeds
        speed_par = speed_par_arr[greatest_diff_index]
        # Find the parallel velocity vector for that same point by multiplying that actual speed by its associated direction vector. 
        # The only purpose of this is to find the perpendicular vector of the total velocity
        v_par = d_hat_arr[greatest_diff_index] * speed_par
        # Find the perpendicular velocity vector by subtracting the parallel component from the total velocity.
        # This uses filtered_commanded_velocity, so it starts with the commanded velocity, but each iteration of the loop updates it so it changes with each loop.
        v_perp = filtered_commanded_velocity - v_par
     
        # FILTERED VELOCITY CALCULATIONS
        # Then create a filtered speed parallel to this point, and set it to the maximum allowed speed towards that point
        filtered_speed_par = allowed_speed_par_arr[greatest_diff_index]
        # Create a filtered parallel veclocity vector using the direction vector and the above new filtered speed
        filtered_v_par = d_hat_arr[greatest_diff_index] * filtered_speed_par
        # To get the final filtered velcoity, take the filtered parallel velocity vector and add back the original perpendicular component
        # Ultimately this slows down the parallel component towards the point with the greatest difference between actual and allowed speed to the maximum allowed speed by that point,
        # while keeping its velocity in the perpendiuclar direcion the same.
        # This is the new velocity that follows the rule of the point with the greatest difference
        filtered_commanded_velocity = filtered_v_par + v_perp

        # A new parallel speed array is now created by again doing matrix-vector multiplication with direction vectors towards all points and the new filtered velocity
        # This gives the new parallel speeds towards all points after the filtering has occured.
        # If all speeds in the speed array are now less than their respective maximum allowed speeds, the loop ends, 
        # as it found a velocity closest to what the pilot commanded that staysfies the rules from all points
        # If the rules are still unsatisfied (speeds are greater than their respective allowed), the loop will run again and again until the conditions are met, and a valid velocity is found
        speed_par_arr = d_hat_arr @ filtered_commanded_velocity

        # Every iteration of the loop increases number of loops by 1.
        # In the event that the loop has iterated over 100 times, the function simply returns zero velocity.
        # This is done to avoid the loop going on forever in the event it can't find a solution that satisfies all rules.
        # Returning zero velocity allows the pilot to change the velocity command on their own instead of stalling forever or giving a suboptimal command.
        # Also return a boolean mask of all False showing which points had effect on the drone. Used to plot which points had effect. All False since none did. Bigger explination on this below.
        num_of_loops += 1
        if num_of_loops > 100:
            return np.array([0,0]), np.zeros(obstacle.shape[0], dtype=bool)

    # The plot needs to show beyond which points the drone just saw, but also which points had an actual effect on the drones velocity.
    # Create boolean mask of points that the speed is at (within some tolerance) the max allowed. The solver sets the speed to the max allowed speed if the point was causing an issue.
    # This means all points that had effect on what the drone did have speeds at (within some tolerance) their max allowed speed.
    influence_point_mask_fov = speed_par_arr >= allowed_speed_par_arr - EPSILON_ALLOWED_SPEED

    # The above mask only has size of points that are actually in the fov. If we want the mask to contain all obstacle points, and it still shows true for only the ones that effected the drone, 
    # we can create an array the size of the full obstacle list, and then put the mask true values back into the correct places in the full list.
    # Create mask of size all obstacle points regardless of fov, set all to False initially.
    influence_point_mask_full = np.zeros(obstacle.shape[0], dtype=bool)

    # This takes the values given in the shorter fov, and puts them back into the full mask of all points, but keeping their positions where they should go.
    # outside_object is the only mask that kept track of al points before the fov filter, so its used.
    # This now creates a mask of all points in the obstacle, only showing true for the ones that effected the drone.
    influence_point_mask_full[outside_object] = influence_point_mask_fov 
    
    # If all failsafes passed, and the solver finished running successfully, return the filtered_commanded_velocity the aolver found, along with the mask of points that had influence on the drone, size of all points.
    return filtered_commanded_velocity, influence_point_mask_full    


# FLIGHT SIMULATION:
def fly(dt, duration, pilot, safety_filter, obstacle, noise_level=0, growth_rate=0, fov_angle=360, fov_range=np.inf, delay=0, starting_position=(0,0)):
    """Simulate the flight of the drone using commanded velocities from a pilot.

    Each step: the pilot gives a commanded velocity; the camera turns to
    face the commanded direction (keeping its last direction if the
    command is zero); the obstacle points pass through a simulated sensor
    (noise along each point's ray, growing with distance, then field of
    view and range); the safety filter adjusts the command using the
    visible, noisy points; and the drone moves with the filtered velocity.
    With a sensing delay, the filter receives the snapshot (position and
    visible readings) from delay seconds ago, while the drone still moves
    from its real, current position. The true obstacle never moves; only
    the filter's view of it is imperfect. The drone is assumed to turn
    instantly to face the commanded direction.

    Args:
        dt (float): Length of each time step in seconds.
        duration (float): Duration of the flight in seconds.
        pilot (callable): Pilot that takes the current time in seconds and
            returns a commanded velocity (vx, vy) in m/s.
        safety_filter (callable): Filter that takes a commanded velocity,
            a position and the visible obstacle points, and returns a safe
            velocity in m/s.
        obstacle (np.ndarray): True obstacle points, shape (M, 2), in
            metres.
        noise_level (float): Base standard deviation of the sensor's
            distance error, in metres (the spread at distance 0).
            Defaults to 0.
        growth_rate (float): Extra standard deviation per metre of
            distance (unitless; 0.05 means 5% of the distance). Defaults
            to 0 (same spread at every distance). With noise_level and
            growth_rate both 0, there is no noise.
        fov_angle (float): Camera field-of-view angle in degrees. Defaults
            to 360 (sees in every direction).
        fov_range (float): Maximum camera range in metres. Defaults to
            np.inf (unlimited).
        delay (float): Sensing delay in seconds, rounded to a whole number
            of time steps. Defaults to 0 (no delay).
        starting_position (tuple[float, float]): Starting position (x, y)
            in metres. Defaults to (0, 0).

    Returns:
        tuple: A tuple (positions_arr, commanded_velocities_log,
            filtered_velocities_log, time_arr, noisy_obstacle_log,
            fov_mask_log, influence_mask_log):
            positions_arr (np.ndarray): Position of the drone at each time
                step, shape (N, 2), where N is the number of steps, in
                metres.
            commanded_velocities_log (np.ndarray): Velocity commanded by
                the pilot during each step, shape (N - 1, 2), in m/s.
                Row k is the command used to move from position k to
                position k + 1.
            filtered_velocities_log (np.ndarray): Velocity actually used
                after the safety filter, shape (N - 1, 2), in m/s. Row k
                matches row k of commanded_velocities_log.
            time_arr (np.ndarray): Time in seconds at the start of each
                step, shape (N - 1,).
            noisy_obstacle_log (np.ndarray): The full set of noisy
                obstacle points at each step, visible or not, shape
                (N - 1, M, 2), in metres.
            fov_mask_log (np.ndarray): Visibility mask at each step,
                shape (N - 1, M). True where the point was visible.
            influence_mask_log (np.ndarray): Influence mask at each step,
                shape (N - 1, M). True where the point's limit shaped the
                filtered velocity. Points that were not visible to the
                filter are always False.
    """
    # Calculate number of steps required to complete the duration at step size dt.
    steps = round((duration / dt) + 1)

    # Create a position vector using a numpy array of size (steps) x 2. Array contains a position for every step in time. Every position is given as a vector (x,y).
    positions_arr = np.zeros((steps, 2))

    # Set the starting position at first position vector at t=0 (x0,y0) in position array to passed starting_position.
    positions_arr[0] = starting_position

    # Create a velocity log using a numpy array of size (steps - 1) x 2. Array contains a velocity for every step between positions. Every velocity is given as a vector (vx,vy).
    # This is NOT used to send velocity commands. Purely to track the velocities that have been commanded from the pilot for data purposes (plotting, etc)
    commanded_velocities_log = np.zeros((steps - 1, 2))

    # Create a velocity log using a numpy array of size (steps - 1) x 2. Array contains a the FILTERED velocity for every step between positions. Every velocity is given as a vector (vx,vy).
    # This is NOT used to send velocity commands. Purely to track the velocities that have been filtered and sent to the drone for data purposes (plotting, etc).
    filtered_velocities_log = np.zeros((steps - 1, 2))

    # Create a time array using a numpy array of shape (steps - 1,). 
    # Uses dt and duration to create an array with time in seconds for every step between positions during the flight.
    # Written this way instead of (0, duration, dt) because that way can cause floating point errors, this way uses integers, then just mulitplies them by the float once
    # This is used for plotting and data purposes. 
    time_arr = np.arange(0, steps - 1) * dt

    # Create an rng with a set seed to use for the noise function. Created outside the loop so that the same rng is created every run. 
    # Every iteration of the loop will get different noise, but every run will have the same noise at each time step.
    # Created outside the noise function so that the same noise doesn't get called every iteration since it would recreate the same rng every loop.
    rng = np.random.default_rng(seed=7)

    # Create a noisy obstacle log using numpy of size (steps - 1) x (obstacle.shape). This is a 3D array, each element is an array of position vectors for each of the points on the noisy obstacle.
    # There is an element for each step in time.
    # This is used for plotting and delay.
    noisy_obstacle_log = np.zeros((steps - 1, *obstacle.shape))

    # Create a fov mask log using numpy of size (steps -1,) x (obstacle.shape[0]).  Each element is a mask of True or False representing whether a point was in the fov or not.
    # A mask is created every step in time (iteration of the loop) as the fov is constantly changing. This holds a mask for each step in time.
    # This way there is a log for every drone position of which obstacle points it actually saw or didn't see.
    # More on this in the add fov function.
    # This is used for plotting and delay.
    fov_mask_log = np.zeros((steps - 1, obstacle.shape[0]), dtype=bool)

    # Create an influence mask log using numpy of size (steps - 1) x (obstacle.shape[0]). Each element is a mask of True or False representing whether a point had influence on the drone's velocity or not.
    # A mask is created every step in time (iteration of the loop) as the influencing points are constantly changing. This holds a mask for each step in time.
    # This way there is a log for every drone position of which obstacle points influenced or didn't influence the drone.
    # More on this in the safety filter function.
    # This is used only for plotting purposes, to see which points had effect on the drones velocity.
    influence_mask_log = np.zeros((steps - 1, obstacle.shape[0]), dtype=bool)

    # Set default direction the drone faces before the loop. In the event velocity is zero it uses the previous velocity to set direction. 
    # If velocity is zero at t = 0, there is no previous, so it will resort to this.
    camera_direction = np.array([1,0])

    # Use delay and dt argument to go from delay in seconds to nnumber of steps by dividing the number of seconds by seconds in a step. 
    # This will get passed into the delay function so it doens't have to be calculated every loop. It doesn't change between iteration.
    delay_steps = round(delay / dt)

    # Loop to simulate motion through time. Start at second position since initial position is already given and added to the position array. 
    # Loop as many times as steps requred (calculated above) to reach complete total duration. Starts at index 1.
    for step in range(1, steps):      
        # Time at the previous position (the point we're stepping from).
        elapsed_time = (dt * step) - dt  

        # Gets the commanded velocity from the pilot (in this case the passed pilot function). 
        commanded_velocity = pilot(elapsed_time)

        # Gets the commanded speed from the pilot by taking the norm of the commanded velocity vector. Used in normalizing this vector to get camera direction below
        commanded_speed = np.linalg.norm(commanded_velocity)

        # Pass the obstacle array through the noise function to create an array of obstacles with noise, along with the noise_level set when the function is called and the rng created above.
        noisy_obstacle_arr = add_noise(obstacle, positions_arr[step-1], noise_level, growth_rate, rng)

        # If the commanded speed is non-zero, set the camera direction to the normalized velocity vector. This is a design choice for the drone to face in the direction of velocity.
        # If the commanded speed is zero (or within some tolerance), do nothing. This keeps the previous camera direction the same until it becomes non-zero again.
        # This avoids having a zero direction when velocity is zero, resulting in the drone not being able to see any points since it isn't facing anywhere.
        if (commanded_speed > EPISLON_ZERO_VELOCITY):
            camera_direction = commanded_velocity / commanded_speed

        # Passes the noisy obstacle array (if no noise, it's just the obstacle array) through the fov function, along with the fov_angle set when the function is called
        # Returns a boolean mask with True for points inside the fov and False for points outside the fov. One for each point in the noisy obstacle array.
        fov_obstacle_mask = add_fov(noisy_obstacle_arr, positions_arr[step-1], camera_direction, fov_angle, fov_range)

        # Adds the noisy obstacle array and fov mask to the logs to use for delay.
        noisy_obstacle_log[step-1] = noisy_obstacle_arr
        fov_mask_log[step-1] = fov_obstacle_mask

        # Use the delay function to create a delayed position and obstacle array, that incorporates both the noise and fov. 
        # Takes the obstacle log, and the fov mask log, indexes both at the same point in time, and uses the boolean mask to filter out the points from the noise obstacle array 
        # that are not in the fov, and keep the ones that are. These delayed values then get passed into the safety filter to simulate delay. 
        # If delay is set at 0, no delay will be added, simply returns current position and current obstacle array by using current mask and noisy obstacle array.
        delayed_position, delayed_fov_noisy_obstacle_arr, delayed_mask_arr = add_delay(positions_arr, noisy_obstacle_log, fov_mask_log, delay_steps, step)

        # Then take the commanded velocity and pass it through the safety filter function, along with the position being stepped from and the full array of noisy obstacles in the fov from above.
        # Safety filter returns a filtered velocity (if necessary, based on checks inside the safety filter function).
        filtered_velocity, influence_mask = safety_filter(commanded_velocity, delayed_position, delayed_fov_noisy_obstacle_arr)

        # Create mask size of all points in obstacle, set to False by default, then change only the points the influence mask found to be True to True.
        all_point_mask = np.zeros(obstacle.shape[0], dtype=bool)
        all_point_mask[delayed_mask_arr] = influence_mask
        
        # Set the current position equal to the previous position plus the difference in position in the time dt (pos2 = pos1 + vdt, v being the filtered velocity returned from safety filter).
        positions_arr[step] = positions_arr[step-1] + filtered_velocity * dt

        # Adds the commanded and filtered velocity, along with the influence mask to the logs to use for plotting.
        commanded_velocities_log[step-1] = commanded_velocity
        filtered_velocities_log[step-1] = filtered_velocity
        influence_mask_log[step-1] = all_point_mask
        

    # After flight simulation is finished, it returns the numpy arrays with the simulated flight position and velocity data filled in, along with all plotting data.
    return positions_arr, commanded_velocities_log, filtered_velocities_log, time_arr, noisy_obstacle_log, fov_mask_log, influence_mask_log


# PLOT THE SIMULATION DATA:
def plot(positions, commanded_velocities, filtered_velocities, time_arr, real_obstacle, noisy_obstacle, noisy_fov_mask, influence_mask, unseen_points, velocity_graphs=True):
    """Plot the flight path, what the drone saw, and the velocities.

    Draws two columns of panels. The top-left panel shows the flight path
    from above (forward x up the screen, sideways y across it) with the
    true obstacle. The top-right panel shows the same path with every
    noisy obstacle reading the drone saw during the flight (red), the
    readings that shaped the filtered velocity (green), the true obstacle
    outline for comparison (black), and optionally the readings it did not
    see (grey). The bottom panels show the commanded and filtered velocity
    over time, one for the x-component (forward) and one for the
    y-component (sideways), on a shared velocity axis. If velocity_graphs
    is False, only the top row is drawn.

    With a sensing delay, influential points are drawn at the current
    step's noisy positions, not the delayed readings the filter actually
    used. They are the same points, with a different noise draw.

    Args:
        positions (np.ndarray): Position of the drone at each time step,
            shape (N, 2), in metres.
        commanded_velocities (np.ndarray): Velocity commanded by the pilot
            during each step, shape (N - 1, 2), in m/s.
        filtered_velocities (np.ndarray): Velocity actually used after the
            safety filter, shape (N - 1, 2), in m/s.
        time_arr (np.ndarray): Time in seconds at the start of each step,
            shape (N - 1,). Used as the x-axis of the velocity panels.
        real_obstacle (np.ndarray): True obstacle points, shape (M, 2), in
            metres.
        noisy_obstacle (np.ndarray): Noisy obstacle readings at each step,
            shape (N - 1, M, 2), in metres.
        noisy_fov_mask (np.ndarray): Visibility mask at each step, shape
            (N - 1, M). True where the reading was visible to the drone.
        influence_mask (np.ndarray): Influence mask at each step, shape
            (N - 1, M). True where the point shaped the filtered velocity.
        unseen_points (bool): If True, also plot the readings the drone
            did not see, in grey.
        velocity_graphs (bool): If True, plot the velocity panels; if
            False, only the top row is drawn. Defaults to True.
    """
    # Create grid of subplots for drone position and commanded velocity and filtered velocity vs time in the x and y directions.
    # If False is passed for velocity_graphs, number of rows is 1, if True, number of rows is True
    # Setting squeeze to false keeps it a (1,2) shape instead of (2,1), allowing for indices like [0,0] even when there is only one row
    # Double figsize height if there is an extra row, so when there is only one it can stay at 5 and not stretch, and when 2 it can stay at 10 and not squeeze
    nrows = 2 if velocity_graphs else 1
    fig, axs = plt.subplots(nrows=nrows, ncols=2, figsize=(10, 5 * nrows), squeeze=False)

    # DRONE POSITION / OBSTACLE GRAPH (REALITY):
    # Slice the position array by columns, taking the column of x positions through time and column of y positions through time, and plotting them against each other.
    # Plot y column as x-axis (horizontal) and x column as y-axis (forward) (drone convention).
    axs[0,0].plot(positions[:,1], positions[:,0], '-o', color='tab:purple', label='Drone Position', markersize=2)
    # Plot wall array in same manner.
    axs[0,0].plot(real_obstacle[:,1],real_obstacle[:,0], '-', color='tab:red', label='Obstacle', linewidth=5)    
    axs[0,0].set_title("Drone Position")
    axs[0,0].set_xlabel("Y Position [m]")
    axs[0,0].set_ylabel("X Position [m]")
    axs[0,0].axis('equal')
    axs[0,0].grid(True)
    axs[0,0].legend()

    # DRONE POSITION / OBSTACLE GRAPH (WHAT THE DRONE SEES):
    # Slice the position array by columns, taking the column of x positions through time and column of y positions through time, and plotting them against each other.
    # Plot y column as x-axis (horizontal) and x column as y-axis (forward) (drone convention).
    axs[0,1].plot(positions[:,1], positions[:,0], '-o', color='tab:purple', label='Drone Position', markersize=2)
    # Plot wall array in same manner.
    # Create an array for the obstacle only containing points that were in the drones fov during flight. This uses the noisy obstacle array
    # and the noisy fov boolean mask passed into this function. The array only keeps elements that the mask shows True for.
    fov_obstacle = noisy_obstacle[noisy_fov_mask]
    # Plot the points in the fov.
    axs[0,1].plot(fov_obstacle[:,1],fov_obstacle[:,0], 'o', color='tab:red', label='Seen Obstacle Points', markersize=1, alpha=0.3)
    # Create an array for the obstacle only containing points that influenced the drone during flight. This uses the noisy obstacle array
    # and the influence boolean mask passed into this function. The array only keeps elements that the mask shows True for.
    influence_obstacle = noisy_obstacle[influence_mask]
    # Plot the points that actually influenced the drone.
    axs[0,1].plot(influence_obstacle[:,1],influence_obstacle[:,0], 'o', color='tab:green', label='Influenced Obstacle Points', markersize=1)
    # Add a line of the real obstacleto show true vs seen
    axs[0,1].plot(real_obstacle[:,1],real_obstacle[:,0], '-', color='#000000', label='Real Obstacle', linewidth=1)    

    # Check if True was passed for unseen_points, and if so, plot the unseen points by taking the inverse of the mask, and plotting those points.
    # True and False get swapped, so all points it did see become False, and all points it did not see become True. Plot these in grey.
    # If False was passed for unseen_points, don't plot this
    if unseen_points:
        unseen_fov_obstacle = noisy_obstacle[~noisy_fov_mask]
        axs[0,1].plot(unseen_fov_obstacle[:,1],unseen_fov_obstacle[:,0], 'o', color='tab:grey', label='Unseen Obstacle Points', markersize=1, alpha=0.1)

    axs[0,1].set_title("What The Drone Sees")
    axs[0,1].set_xlabel("Y Position [m]")
    axs[0,1].set_ylabel("X Position [m]")
    axs[0,1].axis('equal')
    axs[0,1].grid(True)
    # Change the legend images to have regular alpha for the red and grey dots
    legend = axs[0,1].legend()
    for item in legend.legend_handles:
        item.set_alpha(1)
        item.set_markersize(6)


    # SPEED GRAPHS (X AND Y):
    # If True is passed for velocity_graphs, plot the velocity data, if False, don't.
    if velocity_graphs:
        # Commanded/Filtered Velocity vs Time (x)
        axs[1,0].plot(time_arr, commanded_velocities[:, 0], '-o', color='tab:blue', label='Commanded Velocity (X)', markersize=2)
        axs[1,0].plot(time_arr, filtered_velocities[:, 0], '-o', color='tab:red', label='Filtered Velocity (X)', markersize=2)
        axs[1,0].set_title("Commanded/Filtered Velocity Over Time (X)")
        axs[1,0].set_xlabel("Time [s]")
        axs[1,0].set_ylabel("Velocity [m/s]")
        axs[1,0].grid(True)
        axs[1,0].legend()

        # Commanded/Filtered Velocity vs Time (y)  
        axs[1,1].plot(time_arr, commanded_velocities[:, 1], '-o', color='tab:blue', label='Commanded Velocity (Y)', markersize=2)
        axs[1,1].plot(time_arr, filtered_velocities[:, 1], '-o', color='tab:red', label='Filtered Velocity (Y)', markersize=2)
        axs[1,1].set_title("Commanded/Filtered Velocity Over Time (Y)")
        axs[1,1].set_xlabel("Time [s]")
        axs[1,1].set_ylabel("Velocity [m/s]")
        axs[1,1].grid(True)
        axs[1,1].sharey(axs[1,0])
        axs[1,1].legend()

    plt.show()


poly = polygon(np.array([13,-3]), np.array([18,2]), np.array([16, 8]), np.array([14,6]), np.array([9,1]))

positions, commanded_velocities, filtered_velocities, time_arr, noisy_obstacle_array, fov_mask_log, influence_mask_log = fly(.1, 10, diagonal, safety_filter, poly, noise_level=0.1, growth_rate=0.05, fov_angle=90, fov_range=10, delay=0.3)

plot(positions, commanded_velocities, filtered_velocities, time_arr, poly, noisy_obstacle_array, fov_mask_log, influence_mask_log, False, True)