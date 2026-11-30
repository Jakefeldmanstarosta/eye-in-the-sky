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

# Tolerance for safety filter. When setting the speed to the max allowed speed towards a certain point flaot, sometimes the float comes out slightly higher than the original float. We need some tolerance
EPSILON_ALLOWED_SPEED = 1e-6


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
    # Distance between points = length of wall / # of gaps between points. # of gaps = # of points - 1. If we want the distance between points to be constant, we get
    # # of points = (length / distance between points) + 1. This can result in a decimal so we round up and make an integer to feed into numpy.
    # The very max distance between points is actually safety buffer * 2, at this size the safety radiuses touch at a single point. This is a constant set globally
    # At safety buffer / 2, the circular buffer zones are very apparent, the drone oscillates around them. The more points we put the smoother the motion. 
    num_of_points = int(np.ceil((wall_length / (POINT_SPACING) + 1)))

    # Create an array of points from start to end position, with the number of points equal to above calculation.Then return it.
    wall_arr = np.linspace(start_pos, end_pos, num_of_points)
    return wall_arr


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




    # MULTIPLE OBJECT VERSION:
    # DISTANCE CALCULATIONS:
    # Array of displacement vectors from the drone to each point on the obstacle.
    d_obstacle_arr = obstacle - position
    # Array of the euclidean distances from drone to each point on the obstacle, obtained from from displacement vector arrayd_obstacle_arr. 
    # Obtained by taking the norm of each displacement vector (axis=-1 gives an array of norms of the vectors in the array, not a norm of the entire array).
    distance_obstacle_arr = np.linalg.norm(d_obstacle_arr, axis=-1)

    keep = distance_obstacle_arr > EPSILON_DISTANCE
    d_obstacle_arr = d_obstacle_arr[keep]
    distance_obstacle_arr = distance_obstacle_arr[keep]
 
    # Array of normalized displacement vectors using the norms just calculated to get the unit vectors pointing in the directions of each point on the obstacle.
    d_hat_arr = d_obstacle_arr / distance_obstacle_arr[:, np.newaxis]

    # SPEEDS CALCULATIONS:
    # Array of magnitudes of the velocities parallel to the direction of each point on the obstacle. 
    # This is obtained for a single point by taking the dot product of the commanded velocity and direction of the obstacle unit vector.
    # With an array (matrix) of direction vectors (each row is a direction to a point) we can do matrix-vector multiplication to essentially do dot product on each row vector in the matrix.
    # We do matrix-vector mulitplication of the direction vector array and the commanded velocity to get an array with each element corresponding to the parallel speed towards each point.
    speed_par_arr = d_hat_arr @ commanded_velocity

    # FUTURE COLLISION CHECK:
    # Check if the velocity has a component towards any of the points on the obstacle. This is done by checking the sign of the dot products (speed_par_arr).
    # If all points have parallel speed <= 0, there is no component of the commanded velocity towards any of the points on the obstacle, therefore no need to filter.
    # Returns the commanded velocity unchanged before any further calculations.
    if np.all(speed_par_arr <= 0):
        return commanded_velocity



    # CREATE SAFETY BUFFERS:
    # Create a buffer around every pooint on the obstacle (of size SAFETY_BUFFER_DISTANCE) and get the distances to each one. This creates a safe zone in the event that the drone fails to adjust in time
    # Instead of colliding with the obstacle, it will enter the safety buffer in the even of failure avoiding collision with the obstacle.        
    distance_buffer_arr = distance_obstacle_arr - SAFETY_BUFFER_DISTANCE

    # FILTER VECLOCITY:
    # We have to do caluclations on all points regardless of if the time to buffer. 
    # This is because after velcoty gets adjusted, these points need to be checked again as a previosuly safe point could no longer be safe

    # Reduce the parallel speed to keep time until buffer in parallel direction constant at the threshold. 
    # This will smoothly and continously slow down the parallel speed while holding the perpendicular speed until object is "avoided". 
    # v = d/t, with t fixed, so speed falls in proportion to the remaining distance.

    # neagtive only if inside buffer, if negative, return 0 as max allowed speed towards it
    allowed_speed_par_arr = np.maximum(0, distance_buffer_arr / TIME_TO_BUFFER_THRESHOLD)

    filtered_commanded_velocity = commanded_velocity.copy()
    num_of_loops = 0
    while (speed_par_arr > allowed_speed_par_arr + EPSILON_ALLOWED_SPEED).any():
        # runs when any of the speeds are greater than what they are allowed
        diff_speed_vs_allowed = speed_par_arr - allowed_speed_par_arr
        # slow down parallel component by the largest element here. thats the largest difference
        greatest_diff_index = np.argmax(diff_speed_vs_allowed)

        # RESULT OF PRINT STATEMENT DEBUGGING: IT DOES IN FACT SLOW DOWN VELOCTY TOWARDS THE POINT AT GREATEST_DIFF_INDEX AND RETURNS A PROPERLY FILTERED VELOCITY
        speed_par = speed_par_arr[greatest_diff_index]
        v_par = d_hat_arr[greatest_diff_index] * speed_par
        v_perp = filtered_commanded_velocity - v_par
     
        filtered_speed_par = allowed_speed_par_arr[greatest_diff_index]
        filtered_v_par = d_hat_arr[greatest_diff_index] * filtered_speed_par

        filtered_commanded_velocity = filtered_v_par + v_perp

        speed_par_arr = d_hat_arr @ filtered_commanded_velocity
        num_of_loops += 1
        if num_of_loops > 100:
            return np.array([0,0])
    return filtered_commanded_velocity    


    # DISTANCE CALCULATIONS:
    # Displacement vector from the drone to the nearest obstacle point obtained from the smallest element of the array of displacement vectors. Used for both distance and direction.
    d_obstacle = d_obstacle_arr[1]
    # Euclidean distance to obstacle (obtained by taking norm of displacement).
    distance_obstacle = np.linalg.norm(d_obstacle)
    # In the event that the drone is in the same position as the obstacle (within epsilon of it), let the pilot control the drone to get out of the situation. No intervention.
    if distance_obstacle < EPSILON_DISTANCE:
        return commanded_velocity
    # Normalize the displacement vector using the norm just calculated to get the unit vector pointing in the direction of the obstacle.
    d_hat = d_obstacle / distance_obstacle

    # SPEED CALCULATIONS
    # Find the magnitude of the velocity that is parallel to the direction of the obstacle. This is done using dot product.
    speed_par = np.dot(commanded_velocity, d_hat)
    # Find parallel to obstacle component of velocity. This is done by multiplying the direction vector (magnitude 1) by the parallel speed.
    v_par = d_hat * speed_par
    # Use commanded velocity and parallel velocity to find perpendicular component of the velocity vector.
    v_perp = commanded_velocity - v_par

    # FUTURE COLLISION CHECK:
    # Check if the velocity has component towards the obstacle. This is done by checking sign of dot product of commanded velocity and direction to obstacle.
    # If dot product is <= 0, there is no component of the commanded velocity towards the obstacle, therefore no need to filter.
    # Returns the commanded velocity unchanged before any further caluclations.
    if speed_par <= 0:
        return commanded_velocity

    # CREATE SAFETY BUFFER:
    # Create a buffer around the obstacle (of size SAFETY_BUFFER_DISTANCE) and get the distance to it. This creates a safe zone in the event that the drone fails to adjust in time
    # Instead of colliding with the obstacle, it will enter the safety buffer avoiding collision with the obstacle.
    distance_buffer = distance_obstacle - SAFETY_BUFFER_DISTANCE

    # INSIDE SAFETY BUFFER CHECK:
    # Check if the drone is inside the buffer. If so, cut off ALL velocity parallel (as opposed to slowing down) to the obstacle until the drone is outside the buffer.
    # This avoids the drone getting ANY closer to the obstacle while inside the safety buffer zone.
    # Done by checking if the distance to the buffer is zero (on the edge) or negative (inside). 
    # This has already passed the dot product test, so velocity commands directed away from the obect in the buffer are unchanged from preivous check.
    if distance_buffer <= 0:
        # If inside the buffer, return ONLY the perpendicular component of the velocity. This way no parallel velocity is sent, and drone avoids collision in this danger zone.
        return v_perp

    # CHECK TIME TO BUFFER:
    # Use the parallel velocity to check the time until the drone would reach the buffer in the parallel direction. (t=d/v).
    time_to_buffer_parallel = distance_buffer / speed_par

    # FILTER VECLOCITY:
    # If the time until the drone reaches the buffer in the parallel direction is less than the threshold, filter the speed, if not, do nothing (return commanded velocity).
    if time_to_buffer_parallel < TIME_TO_BUFFER_THRESHOLD:
        # Reduce the parallel speed to keep time until buffer in parallel direction constant at the threshold. 
        # This will smoothly and continously slow down the parallel speed while holding the perpendicular speed until object is "avoided". 
        # v = d/t, with t fixed, so speed falls in proportion to the remaining distance.
        filtered_speed_par = distance_buffer / TIME_TO_BUFFER_THRESHOLD
        # Create new parallel velocity vector in the direction of the obstacle to account for the filtered parallel speed.
        # Done by multiplying the scalar filtered speed by the direction vector (magnitude 1)
        filtered_v_par = d_hat * filtered_speed_par
        # Create final new velocity command by adding back the unchanged perpindicular component to the filtered parallel component and return it.
        filtered_commanded_velocity = filtered_v_par + v_perp
        return filtered_commanded_velocity
    # In the event that all failsafes pass, the drone has a velocity component parallel to the object, 
    # but is far enough away that the time until it reaches the buffer is greater than the threshold, do nothing and return the unfilitered commanded velocity
    else:
        return commanded_velocity
    

# FLIGHT SIMULATION:
def fly(dt, duration, pilot, safety_filter, obstacle, starting_position=(0,0)):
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
    filtered_velocities_arr = np.zeros((steps - 1, 2))

    # Create a time array using a numpy array of shape (steps - 1,). 
    # Uses dt and duration to create an array with time in seconds for every step between positions during the flight.
    # Written this way instead of (0, duration, dt) because that way can cause floating point errors, this way uses integers, then just mulitplies them by the float once
    time_arr = np.arange(0, steps - 1) * dt

    # Loop to simulate motion through time. Start at second position since initial position is already given and added to the position array. 
    # Loop as many times as steps requred (calculated above) to reach complete total duration. Starts at index 1.
    for step in range(1, steps):      
        # Time at the previous position (the point we're stepping from).
        elapsed_time = (dt * step) - dt  

        # Gets the commanded velocity from the pilot (in this case the passed pilot function). 
        commanded_velocity = pilot(elapsed_time)

        # Then takes that commanded velocity and passes it through the passed safety filter function, along with position we are stepping from.
        # Safety filter returns a filtered velocity (if necessary based on checks inside the safety filter).
        filtered_velocity = safety_filter(commanded_velocity, positions_arr[step-1], obstacle)
        
        # Set the current position equal to the previous position plus the difference in position in the time dt (pos2 = pos1 + vdt, v being the filtered velocity returned from safety filter).
        positions_arr[step] = positions_arr[step-1] + filtered_velocity * dt

        # Adds the commanded and filtered velocity to the logs to use for graphing.
        commanded_velocities_arr[step-1] = commanded_velocity
        filtered_velocities_arr[step-1] = filtered_velocity


    # After flight simulation is finished, it returns the numpy arrays with the simulated flight position and velocity data filled in. 
    return positions_arr, commanded_velocities_arr, filtered_velocities_arr, time_arr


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
    axs[0].plot(obstacle[:,1],obstacle[:,0], '-o', color='tab:red', label='Obstacle', markersize=3, linewidth=2)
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

wall = build_wall(np.array([5,-3]), np.array([5,2]))
positions, commanded_velocities, filtered_velocities, time_arr = fly(.5, 5, diagonal, safety_filter, wall)
plot(positions, commanded_velocities, filtered_velocities, time_arr, wall, False)

# THIS CODE PRDOUCES AN ERROR BECAUSE IT STILL READS THE EARLIER POINT ALLOWING IT TO FLY RIGHT THROUGH THE SPACE. NEED TO BE FIXED WHEN DRONE LOOKS AT WALLS AS A WHOLE
'''wall = build_wall(np.array([0.1,-2]), np.array([0.1,5]))
positions, commanded_velocities, filtered_velocities, time_arr = fly(0.1, 5, diagonal, safety_filter, wall)
plot(positions, commanded_velocities, filtered_velocities, time_arr, wall, False)'''