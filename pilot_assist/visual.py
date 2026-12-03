"""Static plots and animation of a simulated flight."""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation


def plot(
    positions_arr,
    commanded_velocities_log,
    filtered_velocities_log,
    time_arr,
    real_obstacle,
    noisy_obstacle,
    seen_mask_log,
    influence_mask_log,
    unseen_points=True,
    velocity_graphs=True,
):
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
        positions_arr (np.ndarray): Position of the drone at each time
            step, shape (N, 2), in metres.
        commanded_velocities_log (np.ndarray): Velocity commanded by the
            pilot during each step, shape (N - 1, 2), in m/s.
        filtered_velocities_log (np.ndarray): Velocity actually used
            after the safety filter, shape (N - 1, 2), in m/s.
        time_arr (np.ndarray): Time in seconds at the start of each step,
            shape (N - 1,). Used as the x-axis of the velocity panels.
        real_obstacle (np.ndarray): True obstacle points, shape (M, 2), in
            metres.
        noisy_obstacle (np.ndarray): Noisy obstacle readings at each step,
            shape (N - 1, M, 2), in metres.
        seen_mask_log (np.ndarray): Visibility mask at each step, shape
            (N - 1, M). True where the reading was seen by the drone.
        influence_mask_log (np.ndarray): Influence mask at each step,
            shape (N - 1, M). True where the point shaped the filtered
            velocity.
        unseen_points (bool): If True, also plot the readings the drone
            did not see, in grey. Defaults to True.
        velocity_graphs (bool): If True, plot the velocity panels; if
            False, only the top row is drawn. Defaults to True.
    """
    # Setting squeeze to false keeps it a (1,2) shape instead of (2,),
    # allowing for indices like [0,0] even when there is only one row
    # Height scales with nrows so panels stay same size
    nrows = 2 if velocity_graphs else 1
    fig, axs = plt.subplots(
        nrows=nrows, ncols=2, figsize=(10, 5 * nrows), squeeze=False
    )

    # DRONE POSITION / OBSTACLE GRAPH (REALITY):
    # Slice the position array by column, taking the columns of x and y positions
    # through time. y on the horizontal axis, x on the vertical (drone convention)
    axs[0, 0].plot(
        positions_arr[:, 1],
        positions_arr[:, 0],
        "-o",
        color="tab:purple",
        label="Drone Position (Reality)",
        markersize=2,
    )

    axs[0, 0].plot(
        real_obstacle[:, 1],
        real_obstacle[:, 0],
        "-",
        color="tab:red",
        label="Obstacle",
        linewidth=2,
    )

    axs[0, 0].set_title("Drone Position")
    axs[0, 0].set_xlabel("Y Position [m]")
    axs[0, 0].set_ylabel("X Position [m]")
    axs[0, 0].axis("equal")
    axs[0, 0].grid(True)
    axs[0, 0].legend()

    # DRONE POSITION / OBSTACLE GRAPH (WHAT THE DRONE SEES):
    axs[0, 1].plot(
        positions_arr[:, 1],
        positions_arr[:, 0],
        "-o",
        color="tab:purple",
        label="Drone Position",
        markersize=2,
    )

    # Plot points seen by the drone in red
    seen_obstacle = noisy_obstacle[seen_mask_log]
    axs[0, 1].plot(
        seen_obstacle[:, 1],
        seen_obstacle[:, 0],
        "o",
        color="tab:red",
        label="Seen Obstacle Points",
        markersize=1,
        alpha=0.3,
    )

    # Plot points that influenced the drone's velocity in green
    influence_obstacle = noisy_obstacle[influence_mask_log]
    axs[0, 1].plot(
        influence_obstacle[:, 1],
        influence_obstacle[:, 0],
        "o",
        color="tab:green",
        label="Influential Obstacle Points",
        markersize=1,
    )

    # Add a line of the real obstacle
    axs[0, 1].plot(
        real_obstacle[:, 1],
        real_obstacle[:, 0],
        "-",
        color="#000000",
        label="Real Obstacle",
        linewidth=1,
    )

    if unseen_points:
        # Invert the mask and plot the points that were not seen in grey
        unseen_fov_obstacle = noisy_obstacle[~seen_mask_log]
        axs[0, 1].plot(
            unseen_fov_obstacle[:, 1],
            unseen_fov_obstacle[:, 0],
            "o",
            color="tab:grey",
            label="Unseen Obstacle Points",
            markersize=1,
            alpha=0.1,
        )

    axs[0, 1].set_title("What The Drone Sees")
    axs[0, 1].set_xlabel("Y Position [m]")
    axs[0, 1].set_ylabel("X Position [m]")
    axs[0, 1].axis("equal")
    axs[0, 1].grid(True)
    # Change the legend images for the dots
    legend = axs[0, 1].legend()
    for item in legend.legend_handles:
        item.set_alpha(1)
        item.set_markersize(6)

    # SPEED GRAPHS (X AND Y):
    if velocity_graphs:
        # Commanded/Filtered Velocity vs Time (X):
        axs[1, 0].plot(
            time_arr,
            commanded_velocities_log[:, 0],
            "-o",
            color="tab:blue",
            label="Commanded Velocity (X)",
            markersize=2,
        )
        axs[1, 0].plot(
            time_arr,
            filtered_velocities_log[:, 0],
            "-o",
            color="tab:red",
            label="Filtered Velocity (X)",
            markersize=2,
        )
        axs[1, 0].set_title("Commanded/Filtered Velocity Over Time (X)")
        axs[1, 0].set_xlabel("Time [s]")
        axs[1, 0].set_ylabel("Velocity [m/s]")
        axs[1, 0].grid(True)
        axs[1, 0].legend()

        # Commanded/Filtered Velocity vs Time (Y):
        axs[1, 1].plot(
            time_arr,
            commanded_velocities_log[:, 1],
            "-o",
            color="tab:blue",
            label="Commanded Velocity (Y)",
            markersize=2,
        )
        axs[1, 1].plot(
            time_arr,
            filtered_velocities_log[:, 1],
            "-o",
            color="tab:red",
            label="Filtered Velocity (Y)",
            markersize=2,
        )
        axs[1, 1].set_title("Commanded/Filtered Velocity Over Time (Y)")
        axs[1, 1].set_xlabel("Time [s]")
        axs[1, 1].set_ylabel("Velocity [m/s]")
        axs[1, 1].grid(True)
        axs[1, 1].sharey(axs[1, 0])
        axs[1, 1].legend()

    plt.show()
