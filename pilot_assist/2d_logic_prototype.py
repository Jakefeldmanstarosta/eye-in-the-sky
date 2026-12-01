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

    Points within EPSILON_DISTANCE of the drone are skipped, since the
    direction to them is undefined.

    Args:
        commanded_velocity (np.ndarray): Velocity (vx, vy) commanded by the
            pilot in m/s, shape (2,).
        position (np.ndarray): Current drone position (x, y) in metres,
            shape (2,).
        obstacle (np.ndarray): Obstacle points, shape (M, 2). Each row is
            (x, y) in metres.

    Returns:
        np.ndarray: Safe velocity (vx, vy) in m/s, shape (2,). Equal to the
            commanded velocity if no adjustment was needed.
    """

    # DISTANCE CALCULATIONS:
    # Array of displacement vectors from the drone to each point on the obstacle.
    d_obstacle_arr = obstacle - position
    # Array of the euclidean distances from drone to each point on the obstacle, obtained from from displacement vector arrayd_obstacle_arr. 
    # Obtained by taking the norm of each displacement vector (axis=-1 gives an array of norms of the vectors in the displacement array, without it it gives a norm of the entire array).
    distance_obstacle_arr = np.linalg.norm(d_obstacle_arr, axis=-1)
    # Check if object is outside all the points. Returns an array of booleans, one element for each point on the obstacles.
    # True for outside the object, and False in the event the drone is at the same position (or within EPSILON_DISTANCE) of each point.
    # The points the drone is inside are then removed from the above arrays and any further calculations. This is a design choice. Instead of throwing away the entire filter, it just
    # ignores the point the drone is currently in, giving control to the pilot to get out of the situation, while keeping in mind all other points to avoid making the situation worse.
    outside_object = distance_obstacle_arr > EPSILON_DISTANCE
    # Only keeps elements that outside_object array said were True.
    d_obstacle_arr = d_obstacle_arr[outside_object]
    distance_obstacle_arr = distance_obstacle_arr[outside_object]
    # Array of normalized displacement vectors using the norms just calculated to get the unit vectors pointing in the directions of each point on the obstacle.
    # Increase array distance_obstacle_arr from (x,) to (x,1), so that division is allowed to happen.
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
    if np.all(speed_par_arr <= 0):
        return commanded_velocity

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
    # Create a counter for number of loops the optimizer has gone through. This is used to stop the loop from running 'forever' in the event it can't find an optimal solution.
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
        num_of_loops += 1
        if num_of_loops > 100:
            return np.array([0,0])

    # If all failsafes passed, and the optimizer finished running successfully, return the filtered_commanded_velocity the optimizer found.
    return filtered_commanded_velocity        

# REALISM FUNCTIONS:
def add_noise(obstacle, std_dev, rng):
    """Simulate sensor noise by adding random offsets to obstacle points.

    Each coordinate of each point gets an independent offset drawn from a
    normal distribution with mean 0 and standard deviation std_dev. Call
    this once per time step with the same generator, so each step gets
    fresh noise while the whole run stays repeatable from the seed.
    A std_dev of 0 returns the points unchanged.

    Args:
        obstacle (np.ndarray): True obstacle points, shape (M, 2). Each
            row is (x, y) in metres.
        std_dev (float): Standard deviation of the noise in metres.
        rng (np.random.Generator): Random number generator to draw the
            noise from. Created once per run, not inside this function.

    Returns:
        np.ndarray: Noisy obstacle points, shape (M, 2), in metres.
    """
    # Create array of same shape as the obstacle of offsets to simulate noise.
    noise = rng.normal(loc=0, scale=std_dev, size=obstacle.shape)
    # Add the offsets to all points on the obstacle to simulate a noisy obstacle and return it
    noisy_obstacle = obstacle + noise

    return noisy_obstacle


# FLIGHT SIMULATION:
def fly(dt, duration, pilot, safety_filter, obstacle, noise_level=0, starting_position=(0,0)):
    """Simulate the flight of the drone using commanded velocities from a pilot.

    Args:
        dt (float): Length of each time step in seconds.
        duration (float): Duration of the flight in seconds.
        pilot (callable): Pilot that takes the current time in seconds and
            returns a commanded velocity (vx, vy) in m/s.
        safety_filter (callable): Filter that takes a commanded velocity and
            the current position, and returns a safe velocity in m/s.
        starting_position (tuple[float, float]): Starting position (x, y) in
            metres. Defaults to (0, 0).

    Returns:
        tuple: A tuple (positions_arr, commanded_velocities_arr,
            filtered_velocities_arr, time_arr):
            positions_arr (np.ndarray): Position of the drone at each time
                step, shape (N, 2), where N is the number of steps. Each row
                is (x, y) in metres.
            commanded_velocities_arr (np.ndarray): Velocity commanded by the
                pilot during each step, shape (N - 1, 2), in m/s. Row k is
                the command used to move from position k to position k + 1.
            filtered_velocities_arr (np.ndarray): Velocity actually used
                after the safety filter, shape (N - 1, 2), in m/s. Row k
                matches row k of commanded_velocities_arr.
            time_arr (np.ndarray): Time in seconds at the start of each
                step, shape (N - 1,). Entry k is the time at which row k of
                the velocity arrays was commanded.
    """

    # Calculate number of steps required to complete the duration at step size dt.
    steps = round((duration / dt) + 1)

    # Create a position vector using a numpy array of size (steps) x 2. Array contains a position for every step in time. Every position is given as a vector (x,y).
    positions_arr = np.zeros((steps, 2))

    # Set the starting position at first position vector at t=0 (x0,y0) in position array to passed starting_position.
    positions_arr[0] = starting_position

    # Create a velocity array using a numpy array of size (steps - 1) x 2. Array contains a velocity for every step between positions. Every velocity is given as a vector (vx,vy).
    # This is NOT used to send velocity commands. Purely to track the velocities that have been commanded from the pilot for data purposes (plotting, etc)
    commanded_velocities_arr = np.zeros((steps - 1, 2))

    # Create a velocity array using a numpy array of size (steps - 1) x 2. Array contains a the FILTERED velocity for every step between positions. Every velocity is given as a vector (vx,vy).
    # This is NOT used to send velocity commands. Purely to track the velocities that have been filtered and sent to the drone for data purposes (plotting, etc).
    filtered_velocities_arr = np.zeros((steps - 1, 2))

    # Create a time array using a numpy array of shape (steps - 1,). 
    # Uses dt and duration to create an array with time in seconds for every step between positions during the flight.
    # Written this way instead of (0, duration, dt) because that way can cause floating point errors, this way uses integers, then just mulitplies them by the float once
    # This is used for graphing and data purposes. 
    time_arr = np.arange(0, steps - 1) * dt

    # Create an rng with a set seed to use for the noise function. Created outside the loop so that the same rng is created every run. 
    # Every iteration of the loop will get different noise, but every run will have the same noise at each time step.
    # Created outside the noise function so that the same noise doesn't get called every iteration since it would recreate the same rng every loop.
    rng = np.random.default_rng(seed=7)

    # Create a noisy_obstacle array using numpy of size (steps - 1) x (obstacle.shape). This is a 3D array, each element is an array of position vectors for each of the points on the noisy obstacle.
    # There is an element for each step in time.
    # This is used for graphing and data purposes.
    noisy_obstacle_arr = np.zeros((steps - 1, *obstacle.shape))

    # Loop to simulate motion through time. Start at second position since initial position is already given and added to the position array. 
    # Loop as many times as steps requred (calculated above) to reach complete total duration. Starts at index 1.
    for step in range(1, steps):      
        # Time at the previous position (the point we're stepping from).
        elapsed_time = (dt * step) - dt  

        # Gets the commanded velocity from the pilot (in this case the passed pilot function). 
        commanded_velocity = pilot(elapsed_time)

        # Pass the obstacle array through the noise function to create an array of obstacles with noise, along with the noise_level set when the function is called and the rng created above.
        noisy_obstacle = add_noise(obstacle, noise_level, rng)

        # Then takes that commanded velocity and passes it through the passed safety filter function, along with the position being stepped from and the full array of noisy obstacles from above.
        # Safety filter returns a filtered velocity (if necessary based on checks inside the safety filter).
        filtered_velocity = safety_filter(commanded_velocity, positions_arr[step-1], noisy_obstacle)
        
        # Set the current position equal to the previous position plus the difference in position in the time dt (pos2 = pos1 + vdt, v being the filtered velocity returned from safety filter).
        positions_arr[step] = positions_arr[step-1] + filtered_velocity * dt

        # Adds the commanded and filtered velocity along with filtered obstacle points to the logs to use for graphing.
        commanded_velocities_arr[step-1] = commanded_velocity
        filtered_velocities_arr[step-1] = filtered_velocity
        noisy_obstacle_arr[step-1] = noisy_obstacle

    # After flight simulation is finished, it returns the numpy arrays with the simulated flight position and velocity data filled in. 
    return positions_arr, commanded_velocities_arr, filtered_velocities_arr, time_arr, noisy_obstacle_arr


# PLOT THE SIMULATION DATA:
def plot(positions, commanded_velocities, filtered_velocities, time_arr, obstacle, velocity_graphs):
    """Plot the flight path and the commanded vs filtered velocities.

    Draws three panels side by side:
    - The flight path from above, with forward (x) up the screen and
      sideways (y) across it, plus the obstacle.
    - The x-component (forward) of the commanded and filtered velocity
      over time.
    - The y-component (sideways) of the commanded and filtered velocity
      over time.

    Args:
        positions (np.ndarray): Position of the drone at each time step,
            shape (N, 2). Each row is (x, y) in metres.
        commanded_velocities (np.ndarray): Velocity commanded by the pilot
            during each step, shape (N - 1, 2), in m/s.
        filtered_velocities (np.ndarray): Velocity actually used after the
            safety filter, shape (N - 1, 2), in m/s.
        time_arr (np.ndarray): Time in seconds at the start of each step,
            shape (N - 1,). Used as the x-axis of the velocity panels.
    """
    # Create grid of subplots for drone position and commanded velocity and filtered velocity vs time in the x and y directions.
    # If True is passed for velocity_graphs, make room for them, if false, only make subplot for the drone position.
    if velocity_graphs:
        fig, axs = plt.subplots(nrows=1, ncols=3, figsize=(19.2,4.8))
    else:
        fig, axs = plt.subplots(figsize=(6.4,6.4))
        axs = np.atleast_1d(axs).flatten()

    # DRONE POSITION / OBSTACLE GRAPH:
    # Slice the position array by columns, taking the column of x positions through time and column of y positions through time, and plotting them against each other.
    # Plot y column as x-axis (horizontal) and x column as y-axis (forward) (drone convention).
    axs[0].plot(positions[:,1], positions[:,0], '-o', color='tab:purple', label='Drone Position', markersize=2)
    # Plot wall array in same manner.
    # Reshape the raw noisy obstacle data to an arraay of position vectors
    flattened_obstacle_arr = obstacle.reshape(-1,2)
    axs[0].plot(flattened_obstacle_arr[:,1],flattened_obstacle_arr[:,0], 'o', color='tab:red', label='Obstacle', markersize=1, linewidth=2, alpha=0.1)
    axs[0].set_title("Drone Position")
    axs[0].set_xlabel("Y Position [m]")
    axs[0].set_ylabel("X Position [m]")
    axs[0].axis('equal')
    axs[0].grid(True)
    axs[0].legend()

    # SPEED GRAPHS (X AND Y):
    # If True is passed for velocity_graphs, plot the velocity data, if False, don't.
    if velocity_graphs:
        # Commanded/Filtered Velocity vs Time (x)
        axs[1].plot(time_arr, commanded_velocities[:, 0], '-o', color='tab:blue', label='Commanded Velocity (X)', markersize=2)
        axs[1].plot(time_arr, filtered_velocities[:, 0], '-o', color='tab:red', label='Filtered Velocity (X)', markersize=2)
        axs[1].set_title("Commanded/Filtered Velocity Over Time (X)")
        axs[1].set_xlabel("Time [s]")
        axs[1].set_ylabel("Velocity [m/s]")
        axs[1].grid(True)
        axs[1].legend()

        # Commanded/Filtered Velocity vs Time (y)  
        axs[2].plot(time_arr, commanded_velocities[:, 1], '-o', color='tab:blue', label='Commanded Velocity (Y)', markersize=2)
        axs[2].plot(time_arr, filtered_velocities[:, 1], '-o', color='tab:red', label='Filtered Velocity (Y)', markersize=2)
        axs[2].set_title("Commanded/Filtered Velocity Over Time (Y)")
        axs[2].set_xlabel("Time [s]")
        axs[2].set_ylabel("Velocity [m/s]")
        axs[2].grid(True)
        axs[2].sharey(axs[1])
        axs[2].legend()

    plt.show()


box = build_box(np.array([8,-3]), np.array([13,2]), np.array([9,6]), np.array([4,1]))

positions, commanded_velocities, filtered_velocities, time_arr, noisy_obstacle_array = fly(.1, 15, diagonal, safety_filter, box, 0.1)

plot(positions, commanded_velocities, filtered_velocities, time_arr, noisy_obstacle_array, True)


# THIS CODE PRODUCED AN ERROR IN STAGE 3, FIXED IN STAGE 4, GOOD FOR PAPER
'''wall = build_wall(np.array([0.1,-2]), np.array([0.1,5]))
positions, commanded_velocities, filtered_velocities, time_arr = fly(0.1, 5, diagonal, safety_filter, wall)
plot(positions, commanded_velocities, filtered_velocities, time_arr, wall, False)'''