"""Static plots and animation of a simulated flight."""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter


def _set_position_limits(ax, all_positions, margin):
    """Fit a position panel's view to every point it will show, with equal scaling.

    The points are registered in the axes' data limits, not set as view
    limits, so the view is built from them; this works even in an
    animation whose artists start empty. Equal aspect then widens one
    axis's range rather than shrinking the panel, so both position
    panels stay the same size as the velocity panels.

    Args:
        ax (matplotlib.axes.Axes): Position panel to size.
        all_positions (np.ndarray): Every point drawn on the panel, shape
            (K, 2), each row (x, y) in metres.
        margin (float): Padding on each side, as a fraction of the data
            range (0.05 means 5%).
    """
    # Register positions in the data limits
    # [:, ::-1]: swaps to (y,x) for drone convention
    ax.update_datalim(all_positions[:, ::-1])
    ax.margins(margin)
    # Fit the view to the above data limits
    ax.autoscale_view()
    # Equal metres both ways. This widens the view to achieve this instead of shrinking the panel
    ax.set_aspect("equal", adjustable="datalim")


def _style_position_axis(ax, title):
    """Give a position panel its title, axis labels and grid.

    Args:
        ax (matplotlib.axes.Axes): Position panel to style.
        title (str): Panel title.
    """
    ax.set_title(title)
    ax.set_xlabel("Y Position [m]")
    ax.set_ylabel("X Position [m]")
    ax.grid(True)


def _set_velocity_limits(ax, time_arr, all_velocities, margin):
    """Set a velocity panel's limits: the full flight in time, all velocities in range.

    Every velocity panel gets the same limits, so the x and y components
    can be compared directly.

    Args:
        ax (matplotlib.axes.Axes): Velocity panel to size.
        time_arr (np.ndarray): Time at the start of each step, shape (N - 1,),
            in seconds.
        all_velocities (np.ndarray): Commanded and filtered velocities
            together, shape (2N - 2, 2), in m/s.
        margin (float): Padding above and below the data, in m/s.
    """
    ax.set_xlim(time_arr[0], time_arr[-1])
    ax.set_ylim(all_velocities.min() - margin, all_velocities.max() + margin)


def _style_velocity_axis(ax, title):
    """Give a velocity panel its title, axis labels and grid.

    Args:
        ax (matplotlib.axes.Axes): Velocity panel to style.
        title (str): Panel title.
    """
    ax.set_title(title)
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Velocity [m/s]")
    ax.grid(True)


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
    """Plot the whole flight: ground truth, the drone's view, and the velocities.

    The top row shows the flight from above (forward x up the screen,
    sideways y across it). "Ground Truth" shows the drone's path and final
    position with the true obstacle. "Drone POV" shows the same path with
    every noisy reading the drone saw during the flight (red), the ones
    that shaped the filtered velocity (green), optionally the ones it did
    not see (grey), and the true obstacle as a dashed reference. Readings
    from every step are overlaid, so they are drawn small and transparent.
    The bottom row shows commanded (dashed) and filtered velocity over time,
    forward (x) and sideways (y). If velocity_graphs is False, only the top
    row is drawn. Legends sit outside the panels, so they never cover data.

    Limits and styling match animation(), so the static plot looks like the
    animation's last frame with the whole history overlaid.

    With a sensing delay, readings are drawn at each step's own noisy
    positions, not the delayed copies the filter actually used. They are
    the same points with a different noise draw.

    Args:
        positions_arr (np.ndarray): Position of the drone at each time
            step, shape (N, 2), in metres.
        commanded_velocities_log (np.ndarray): Velocity commanded by the
            pilot during each step, shape (N - 1, 2), in m/s.
        filtered_velocities_log (np.ndarray): Velocity actually used
            after the safety filter, shape (N - 1, 2), in m/s.
        time_arr (np.ndarray): Time in seconds at the start of each step,
            shape (N - 1,).
        real_obstacle (np.ndarray): True obstacle points, shape (M, 2), in
            metres.
        noisy_obstacle (np.ndarray): Noisy obstacle readings at each step,
            shape (N - 1, M, 2), in metres.
        seen_mask_log (np.ndarray): Visibility mask at each step, shape
            (N - 1, M). True where the reading was seen.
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
        nrows=nrows,
        ncols=2,
        figsize=(9.5, 4.5 * nrows),
        squeeze=False,
        layout="constrained",
    )

    # DRONE POSITION / OBSTACLE GRAPH (GROUND TRUTH):
    # y on the horizontal axis, x on the vertical (drone convention)
    (trail_reality_line,) = axs[0, 0].plot(
        positions_arr[:, 1],
        positions_arr[:, 0],
        "-",
        color="tab:purple",
        label="Drone Trail",
        linewidth=2,
    )

    # Plot the 'drone' marker at the final position
    (drone_reality_line,) = axs[0, 0].plot(
        positions_arr[-1, 1],
        positions_arr[-1, 0],
        "P",
        color="black",
        label="Drone Position",
        markersize=10,
    )

    (obstacle_line,) = axs[0, 0].plot(
        real_obstacle[:, 1],
        real_obstacle[:, 0],
        "-",
        color="black",
        label="Obstacle",
        linewidth=2,
    )

    # Manually size the position panels (not autoscale) so they match animation
    # Flatten the log to one (x,y) per row: ((steps - 1) * M, 2)
    all_noisy_points = noisy_obstacle.reshape(-1, 2)
    # One array with every point drawn on the position panels:
    all_positions = np.vstack(
        [positions_arr, real_obstacle, all_noisy_points]
    )  # ((steps) + M + ((steps-1) * M), 2), m, (x, y)

    _set_position_limits(axs[0, 0], all_positions, 0.05)
    _style_position_axis(axs[0, 0], "Ground Truth")

    # DRONE POSITION / OBSTACLE GRAPH (DRONE POV):
    (trail_drone_pov_line,) = axs[0, 1].plot(
        positions_arr[:, 1],
        positions_arr[:, 0],
        "-",
        color="tab:purple",
        label="Drone Trail",
        linewidth=2,
    )

    (drone_drone_pov_line,) = axs[0, 1].plot(
        positions_arr[-1, 1],
        positions_arr[-1, 0],
        "P",
        color="black",
        label="Drone Position",
        markersize=10,
    )

    # Unseen points are optional
    # Note that leaving them out also keeps them out of the legend
    if unseen_points:
        # Invert the mask and plot the points that were not seen in grey
        unseen_fov_obstacle = noisy_obstacle[~seen_mask_log]
        (unseen_obstacle_line,) = axs[0, 1].plot(
            unseen_fov_obstacle[:, 1],
            unseen_fov_obstacle[:, 0],
            "o",
            color="tab:grey",
            label="Unseen Obstacle Points",
            markersize=1,
            alpha=0.1,
        )

    # Plot points seen by the drone in red
    seen_obstacle = noisy_obstacle[seen_mask_log]
    (seen_obstacle_line,) = axs[0, 1].plot(
        seen_obstacle[:, 1],
        seen_obstacle[:, 0],
        "o",
        color="tab:red",
        label="Seen Obstacle Points",
        markersize=1,
        alpha=0.1,
    )

    # Reference outline of the true obstacle, above seen and unseen points
    # but below the influential points (to maximize their visibility)
    (reference_obstacle_line,) = axs[0, 1].plot(
        real_obstacle[:, 1],
        real_obstacle[:, 0],
        "--",
        color="black",
        label="Obstacle (Reference)",
        linewidth=1,
    )

    # Plot points that influenced the drone's velocity in green
    influence_obstacle = noisy_obstacle[influence_mask_log]
    (influence_obstacle_line,) = axs[0, 1].plot(
        influence_obstacle[:, 1],
        influence_obstacle[:, 0],
        "o",
        color="tab:green",
        label="Influential Obstacle Points",
        markersize=3,
    )

    _set_position_limits(axs[0, 1], all_positions, 0.05)
    _style_position_axis(axs[0, 1], "Drone POV")

    # LEGEND FOR POSITION PLOTS:
    # List of lines stored from the plot calls above
    # Ordered so related items are grouped
    position_legend_handles = [
        drone_reality_line,
        trail_reality_line,
        obstacle_line,
        reference_obstacle_line,
        seen_obstacle_line,
        influence_obstacle_line,
    ]

    if unseen_points:
        position_legend_handles.append(unseen_obstacle_line)

    ncols = 4 if unseen_points else 3
    position_legend = fig.legend(
        handles=position_legend_handles,
        loc="outside upper center",
        ncol=ncols,
        fontsize="small",
    )

    # Ensures legend icons are solid and same size
    # The plotted points keep their alpha and size
    for item in position_legend.legend_handles:
        item.set_alpha(1)
        item.set_markersize(6)

    # SPEED GRAPHS (X AND Y):
    if velocity_graphs:
        # Commanded/Filtered Velocity vs Time (X):
        (commanded_velocity_x_line,) = axs[1, 0].plot(
            time_arr,
            commanded_velocities_log[:, 0],
            "--",
            color="black",
            label="Commanded Velocity",
            linewidth=2,
        )
        (filtered_velocity_x_line,) = axs[1, 0].plot(
            time_arr,
            filtered_velocities_log[:, 0],
            "-",
            color="tab:purple",
            label="Filtered Velocity",
            linewidth=2,
        )

        # Manually set to match animation
        all_velocities = np.vstack([commanded_velocities_log, filtered_velocities_log])

        _set_velocity_limits(axs[1, 0], time_arr, all_velocities, 0.25)
        _style_velocity_axis(axs[1, 0], "Forward Velocity (x)")

        # Commanded/Filtered Velocity vs Time (Y):
        (commanded_velocity_y_line,) = axs[1, 1].plot(
            time_arr,
            commanded_velocities_log[:, 1],
            "--",
            color="black",
            label="Commanded Velocity",
            linewidth=2,
        )
        (filtered_velocity_y_line,) = axs[1, 1].plot(
            time_arr,
            filtered_velocities_log[:, 1],
            "-",
            color="tab:purple",
            label="Filtered Velocity",
            linewidth=2,
        )

        _set_velocity_limits(axs[1, 1], time_arr, all_velocities, 0.25)
        _style_velocity_axis(axs[1, 1], "Sideways Velocity (y)")

        # Shared legend below the velocity plots
        # y-panel lines look identical, so x ones represent both
        fig.legend(
            handles=[commanded_velocity_x_line, filtered_velocity_x_line],
            loc="outside lower center",
            ncol=2,
            fontsize="small",
        )

    plt.show()


def animation(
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
    playback_speed=1,
    save_path=None,
):
    """Animate the flight step by step, and show it or save it as a GIF.

    Uses the same layout, colours, limits and legends as plot(), but each
    frame shows one step: the drone's path so far and its current position,
    only that step's seen (red), influential (green) and optionally unseen
    (grey) readings, and the velocities up to that time. The true obstacle
    stays fixed, solid on "Ground Truth" and dashed on "Drone POV" as a
    reference.

    Frames are spaced by the simulation's own time step (taken from
    time_arr), so playback aims for real time; slow drawing can make the
    live window lag, but a saved GIF always plays in real time. There is
    one frame per log entry (N - 1), so the drone's final position is not
    shown.

    Args:
        positions_arr (np.ndarray): Position of the drone at each time
            step, shape (N, 2), in metres.
        commanded_velocities_log (np.ndarray): Velocity commanded by the
            pilot during each step, shape (N - 1, 2), in m/s.
        filtered_velocities_log (np.ndarray): Velocity actually used
            after the safety filter, shape (N - 1, 2), in m/s.
        time_arr (np.ndarray): Time in seconds at the start of each step,
            shape (N - 1,). Also sets the frame spacing.
        real_obstacle (np.ndarray): True obstacle points, shape (M, 2), in
            metres.
        noisy_obstacle (np.ndarray): Noisy obstacle readings at each step,
            shape (N - 1, M, 2), in metres.
        seen_mask_log (np.ndarray): Visibility mask at each step, shape
            (N - 1, M). True where the reading was seen.
        influence_mask_log (np.ndarray): Influence mask at each step,
            shape (N - 1, M). True where the point shaped the filtered
            velocity.
        unseen_points (bool): If True, also show the readings the drone
            did not see, in grey. Defaults to True.
        velocity_graphs (bool): If True, show the velocity panels; if
            False, only the top row is drawn. Defaults to True.
        save_path (str | None): If given, render every frame and save the
            animation as a GIF at this path (e.g. "media/flight.gif")
            instead of showing it. Defaults to None (show in a window).
    """
    # Setting squeeze to false keeps it a (1,2) shape instead of (2,),
    # allowing for indices like [0,0] even when there is only one row
    # Height scales with nrows so panels stay same size
    nrows = 2 if velocity_graphs else 1
    fig, axs = plt.subplots(
        nrows=nrows,
        ncols=2,
        figsize=(9.5, 4.5 * nrows),
        squeeze=False,
        layout="constrained",
    )

    # DRONE POSITION / OBSTACLE GRAPH (REALITY):
    # y on the horizontal axis, x on the vertical (drone convention)
    drone_x = positions_arr[:, 1]
    drone_y = positions_arr[:, 0]

    (trail_reality_line,) = axs[0, 0].plot(
        [], [], "-", color="tab:purple", label="Drone Trail", linewidth=2
    )

    (drone_reality_line,) = axs[0, 0].plot(
        [], [], "P", color="black", label="Drone Position", markersize=10
    )

    (obstacle_line,) = axs[0, 0].plot(
        real_obstacle[:, 1],
        real_obstacle[:, 0],
        "-",
        color="black",
        label="Obstacle",
        linewidth=2,
    )

    # Manually size the position panels (not autoscale) so they match plot
    # Flatten the log to one (x,y) per row: ((steps - 1) * M, 2)
    all_noisy_points = noisy_obstacle.reshape(-1, 2)
    # One array with every point drawn on the position panels:
    all_positions = np.vstack([positions_arr, real_obstacle, all_noisy_points])

    _set_position_limits(axs[0, 0], all_positions, 0.05)
    _style_position_axis(axs[0, 0], "Ground Truth")

    # DRONE POSITION / OBSTACLE GRAPH (WHAT THE DRONE SEES):
    (trail_drone_pov_line,) = axs[0, 1].plot(
        [], [], "-", color="tab:purple", label="Drone Trail", linewidth=2
    )

    (drone_drone_pov_line,) = axs[0, 1].plot(
        [], [], "P", color="black", label="Drone Position", markersize=10
    )

    # Unseen points are optional
    # Note that leaving them out also keeps them out of the legend
    if unseen_points:
        # Plot the points that were not seen in grey
        (unseen_obstacle_line,) = axs[0, 1].plot(
            [],
            [],
            "o",
            color="tab:grey",
            label="Unseen Obstacle Points",
            markersize=2,
            alpha=0.5,
        )

    # Plot points seen by the drone in red
    (seen_obstacle_line,) = axs[0, 1].plot(
        [],
        [],
        "o",
        color="tab:red",
        label="Seen Obstacle Points",
        markersize=3,
        alpha=0.6,
    )

    # Reference outline of the true obstacle, above seen and unseen points
    # but below the influential points (to maximize their visibility)
    (reference_obstacle_line,) = axs[0, 1].plot(
        real_obstacle[:, 1],
        real_obstacle[:, 0],
        "--",
        color="black",
        label="Obstacle (Reference)",
        linewidth=1,
    )

    # Plot points that influenced the drone's velocity in green
    (influence_obstacle_line,) = axs[0, 1].plot(
        [],
        [],
        "o",
        color="tab:green",
        label="Influential Obstacle Points",
        markersize=5,
    )

    _set_position_limits(axs[0, 1], all_positions, 0.05)
    _style_position_axis(axs[0, 1], "Drone POV")

    position_legend_handles = [
        drone_reality_line,
        trail_reality_line,
        obstacle_line,
        reference_obstacle_line,
        seen_obstacle_line,
        influence_obstacle_line,
    ]
    if unseen_points:
        position_legend_handles.append(unseen_obstacle_line)
    ncols = 4 if unseen_points else 3
    position_legend = fig.legend(
        handles=position_legend_handles,
        loc="outside upper center",
        ncol=ncols,
        fontsize="small",
    )

    for item in position_legend.legend_handles:
        item.set_alpha(1)
        item.set_markersize(6)

    # SPEED GRAPHS (X AND Y):
    if velocity_graphs:
        commanded_velocity_x = commanded_velocities_log[:, 0]
        commanded_velocity_y = commanded_velocities_log[:, 1]
        filtered_velocity_x = filtered_velocities_log[:, 0]
        filtered_velocity_y = filtered_velocities_log[:, 1]

        # Forward Velocity (x):
        (commanded_velocity_x_line,) = axs[1, 0].plot(
            [], [], "--", color="black", label="Commanded Velocity", linewidth=2
        )
        (filtered_velocity_x_line,) = axs[1, 0].plot(
            [], [], "-", color="tab:purple", label="Filtered Velocity", linewidth=2
        )

        # Manually set to match plot
        all_velocities = np.vstack([commanded_velocities_log, filtered_velocities_log])

        _set_velocity_limits(axs[1, 0], time_arr, all_velocities, 0.25)
        _style_velocity_axis(axs[1, 0], "Forward Velocity (x)")

        # Sideways Velocity (y):
        (commanded_velocity_y_line,) = axs[1, 1].plot(
            [], [], "--", color="black", label="Commanded Velocity", linewidth=2
        )
        (filtered_velocity_y_line,) = axs[1, 1].plot(
            [], [], "-", color="tab:purple", label="Filtered Velocity", linewidth=2
        )

        _set_velocity_limits(axs[1, 1], time_arr, all_velocities, 0.25)
        _style_velocity_axis(axs[1, 1], "Sideways Velocity (y)")

        fig.legend(
            handles=[commanded_velocity_x_line, filtered_velocity_x_line],
            loc="outside lower center",
            ncol=2,
            fontsize="small",
        )

    # Called by FuncAnimation once per frame
    # Updates every moving artist to show (up to) step 'step'
    def update(step):
        # Trail: All points up until current step to show history
        # Drone: Just current point
        trail_reality_line.set_data(drone_x[: step + 1], drone_y[: step + 1])
        drone_reality_line.set_data([drone_x[step]], [drone_y[step]])

        trail_drone_pov_line.set_data(drone_x[: step + 1], drone_y[: step + 1])
        drone_drone_pov_line.set_data([drone_x[step]], [drone_y[step]])

        # All seen points ONLY at current step (no history accumulation)
        step_seen_obstacle = noisy_obstacle[step][seen_mask_log[step]]
        seen_obstacle_line.set_data(step_seen_obstacle[:, 1], step_seen_obstacle[:, 0])

        # All influential points ONLY at current step (no history accumulation)
        step_influence_obstacle = noisy_obstacle[step][influence_mask_log[step]]
        influence_obstacle_line.set_data(
            step_influence_obstacle[:, 1], step_influence_obstacle[:, 0]
        )

        # Return this list instead of individual lines
        # Optional artists are added below if they exist
        change = [
            trail_reality_line,
            drone_reality_line,
            trail_drone_pov_line,
            drone_drone_pov_line,
            seen_obstacle_line,
            influence_obstacle_line,
        ]

        if unseen_points:
            # All unseen points ONLY at current step (no history accumulation)
            step_unseen_obstacle = noisy_obstacle[step][~seen_mask_log[step]]
            unseen_obstacle_line.set_data(
                step_unseen_obstacle[:, 1], step_unseen_obstacle[:, 0]
            )
            # If unseen points are on, add the line to the return list
            change.append(unseen_obstacle_line)

        if velocity_graphs:
            # Velocities up to the current step (history accumulates)
            commanded_velocity_x_line.set_data(
                time_arr[: step + 1], commanded_velocity_x[: step + 1]
            )
            filtered_velocity_x_line.set_data(
                time_arr[: step + 1], filtered_velocity_x[: step + 1]
            )

            commanded_velocity_y_line.set_data(
                time_arr[: step + 1], commanded_velocity_y[: step + 1]
            )
            filtered_velocity_y_line.set_data(
                time_arr[: step + 1], filtered_velocity_y[: step + 1]
            )

            # If velocity graphs are turned on, add their lines to the return list
            change += [
                commanded_velocity_x_line,
                commanded_velocity_y_line,
                filtered_velocity_x_line,
                filtered_velocity_y_line,
            ]

        return change

    # Same dt fly() used to obtain the data being plotted
    # Increments are dt, so t[1] - t[0] = dt
    dt = time_arr[1] - time_arr[0]

    # Positions array contains one more entry than the logs
    # This is because there's a position at both ends of a step
    # Animation gets cut off one position short but makes no noticeable difference
    # Convert dt to milliseconds, divide by playback_speed (1 = real time, lag can slow it)
    anim = FuncAnimation(
        fig,
        update,
        frames=len(noisy_obstacle),
        interval=(dt * 1000) / playback_speed,
        blit=True,
    )

    # If a save path was specified, save the animation as a GIF to that path
    # Otherwise display the animation
    if save_path:
        # Render each frame to a GIF
        # FPS = 1 / dt so it plays in real time (At 1x playback speed)
        # Increasing playback speed multiplies the fps
        anim.save(save_path, writer=PillowWriter(fps=(playback_speed / dt)), dpi=70)
        # Close figure in memory
        plt.close(fig)
    else:
        plt.show()
