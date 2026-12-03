"""Build obstacles (walls, polygons) as evenly spaced points."""

import numpy as np
from config import POINT_SPACING


def build_wall(start_pos, end_pos):
    """Build a wall as a row of evenly spaced obstacle points.

    The number of points is rounded up, so the actual spacing is at most
    POINT_SPACING and the points divide the wall evenly. This is well
    under 2 * SAFETY_BUFFER_DISTANCE, so the buffers around neighbouring
    points overlap and the drone can't slip between them. Both the start
    and end positions are included.

    Args:
        start_pos (array-like): Start of the wall (x, y) in metres, e.g.
            a tuple, list or array of length 2.
        end_pos (array-like): End of the wall (x, y) in metres, length 2.

    Returns:
        np.ndarray: Points along the wall, shape (M, 2), where M is the
            number of points. Each row is (x, y) in metres.
    """
    # Convert python lists/tuples to NumPy arrays. NumPy arrays pass through unchanged
    start_pos = np.asarray(start_pos, dtype=float)
    end_pos = np.asarray(end_pos, dtype=float)

    wall_length = np.linalg.norm(end_pos - start_pos)  # (m)

    # n points makes n-1 gaps: d = L / (n - 1) -> n = (L / d) + 1, rounded up
    num_of_points = int(np.ceil(wall_length / (POINT_SPACING) + 1))

    wall_arr = np.linspace(start_pos, end_pos, num_of_points)  # (M, 2)
    return wall_arr


def polygon(*points):
    """Build a closed polygon obstacle from any number of corner points.

    Corners are joined in the order given, and the last corner is joined
    back to the first to close the shape. Each side is built with
    build_wall, so the points along each side have the same spacing as a
    wall. Corners are shared by adjacent sides, so each corner point
    appears twice in the result; this has no effect on the filter.

    Args:
        *points (array-like): Corner points in order around the perimeter
            (clockwise or anticlockwise), each (x, y) in metres, e.g. a
            tuple, list or array of length 2. At least 3 are needed for a
            closed shape.

    Returns:
        np.ndarray: Obstacle points around the whole perimeter, shape
            (M, 2), in metres.
    """
    sides_ls = []
    for index in range(len(points)):
        # Modulo allows the final point to loop back around to the first argument to close the polygon
        side_arr = build_wall(points[index], points[(index + 1) % len(points)])
        sides_ls.append(side_arr)
    polygon_arr = np.concatenate(sides_ls)
    return polygon_arr
