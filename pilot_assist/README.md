# Pilot-Assist Obstacle Avoidance — 2D Prototype Simulator

![Demo flight animation](media/demo_gif.gif)

*The drone flies straight ahead toward a triangular obstacle, with a 90° FOV, 10 m range, distance-scaled ray noise and a 0.3 s sensing delay (shown at 3× speed). Each frame shows only what the drone sees at that moment: red points are visible readings, green points are the ones currently shaping the filtered velocity, and the dashed outline is the true obstacle, shown for reference only (the drone never sees it).*

![Demo flight, full history](media/demo_png.png)

*The same flight as a static plot, with every step's readings overlaid. The green band traces the obstacle face that steered the drone around the triangle.*

A 2D Python simulator for a **pilot-assist safety filter** for a quadcopter. The pilot stays in control: the filter leaves their command alone when it's safe, and only removes the part of it that would bring the drone too close to an obstacle. It does nothing far from obstacles and acts strongly close to them.

This is a prototype of the guidance logic for the QMIND Quadcopter Computer Vision project (with ARA Robotics), where a single camera and a depth model provide obstacle points in real time.

## The idea

Each obstacle point $i$ limits how fast the drone may move **toward** it. With $\hat d_i$ the unit vector from the drone to the point, $d_i$ its distance, $b$ the safety buffer and $T$ the time-to-buffer threshold:

$$
\hat d_i \cdot v \;\le\; s_i = \max\!\left(0,\ \frac{d_i - b}{T}\right)
$$

- Far away, $s_i$ is large and the pilot's command passes through unchanged.
- Closer in, the closing speed is capped, so the drone slows smoothly.
- Inside the buffer, $s_i = 0$: the drone can't get any closer, but can still move sideways or away. It is never pushed, so the pilot stays in control.

The filter starts from the pilot's command and repeatedly fixes the most-violated limit by removing just the excess speed toward that point (keeping the sideways part), then re-checks every point. The result is never faster than the command. If no safe velocity is found within a pass limit, it returns zero velocity, which satisfies every limit.

This is a simple form of a **control barrier function (CBF) safety filter**, solved with iterative projection rather than a quadratic-programming solver.

## What the simulator models

| Stage | Feature |
|---|---|
| 1 | Single obstacle point |
| 2 | Walls as rows of points |
| 3 | Closest-point-only filter (baseline; leaks at corners) |
| 4 | Multi-point filter over every visible point |
| 5 | Boxes and arbitrary polygons |
| 6 | Sensor noise along each point's ray, growing with distance |
| 7 | Camera field of view and range |
| 8 | Sensing delay |
| 9 | Influence mask: which points actually shaped each command |

**Sensor model.** Noise is applied along the line of sight only, like a depth camera, with standard deviation $\sigma_i = \sigma_0 + k\,d_i$. The camera faces the commanded direction and sees only points within its field-of-view angle and range. With delay, the filter acts on the snapshot (position and readings) from some time ago while the drone moves from its true position.

**Influence.** A point counts as influential at a step if the final velocity sits exactly on its limit. Equivalently, removing that point would change what the drone does. Points that were violated by the command but fixed for free when a neighbouring point was fixed are not influential.

## Conventions

- SI units throughout (m, s, m/s).
- Body axes follow PX4's FRD convention: **x forward, y right**. Plots show y across the screen and x up it.

## Project structure

```
config.py          constants and conventions
geometry.py        distance and displacement helpers
obstacles.py       walls and polygons as evenly spaced points
pilots.py          example pilot inputs (time -> commanded velocity)
sensor.py          ray noise, field of view and range, delay
safety_filter.py   the safety filter
sim.py             flight simulation loop
visual.py          plots and animation
run_demo.py        example run
```

`fly` takes the safety filter as an argument, so a different filter (for example a QP-based one) can be swapped in without touching the simulation loop.

## Running it

```bash
pip install -r requirements.txt
python run_demo.py
```

This opens an animation of the demo flight. Edit `run_demo.py` to change the pilot, the sensor settings (`IDEAL` or `REALISTIC`) or the obstacle, to show the static plot instead, or to save the animation as a GIF.

## Known limitations

- **2D only**, with point-mass motion: the drone reaches the filtered velocity instantly and turns instantly to face its command.
- **No occlusion:** points behind other surfaces still count as visible if they're within the field of view and range. Hidden points are farther away than the visible face, so their limits are rarely active, which the influence plot confirms.
- **Radial-only noise:** no sideways error, and noise is independent from step to step.
- **Iterative projection** finds a safe velocity, but not always the closest safe velocity to the command. A QP solver would give the exact optimum.

## Next steps

- Compare against a QP solver (e.g. CVXPY): closeness to the command, active points, run time.
- Metrics and tests (e.g. the output is never faster than the command; zero command gives zero output).
- Move to 3D in Gazebo with PX4 SITL, then onto the real drone.


## About this project

The simulator, algorithm and code are my own work, written by hand. Docstrings and this README were drafted with help from an AI assistant (Claude) and edited by me.