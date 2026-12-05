# Pilot-Assist Obstacle Avoidance — 2D Prototype

A 2D Python simulator for a **pilot-assist safety filter** for a quadcopter. The pilot stays in control: the filter leaves their command alone when it's safe, and only slows down the part of it that moves the drone toward an obstacle. Far from obstacles it does nothing, and the closer the drone gets, the more it limits that approach speed.

This is a prototype of the guidance logic for the QMIND Quadcopter Computer Vision project, where a single camera and a depth model provide obstacle points in real time.

![Demo flight animation](media/demo_gif.gif)

*Shown at 3× speed.* The pilot's command never changes: fly straight ahead at 2 m/s, a path that would hit the triangular obstacle. Everything else in the flight comes from the safety filter. As the drone nears the angled wall, the filter limits the part of its velocity heading into the wall and keeps the part running along it, so the drone slows and slides around the obstacle instead of hitting it.

- **Top left, ground truth:** the drone's real path and the true obstacle.
- **Top right, drone POV:** only what the drone senses at that moment, with a 90° field of view, 10 m range, distance-scaled noise and a 0.3 s delay. Red points are its noisy readings, green points are the ones currently limiting its velocity, and the dashed outline is the true obstacle, shown for reference only (the drone never sees it).
- **Bottom:** commanded vs filtered velocity over time, forward (x) and sideways (y).

![Demo flight, full history](media/demo_png.png)

*The same flight as a static plot, with every step's readings overlaid. The green band traces the obstacle face that shaped the drone's path around the triangle.*

## Running it

```bash
pip install -r requirements.txt
python run_demo.py
```

This opens an animation of the demo flight. To experiment, open `run_demo.py`: the `TRY` comments list everything you can change, including the pilot, the obstacle, the sensor and filter settings, the playback speed, saving a GIF, and more.

## The idea

**The pilot stays in control.** The filter is designed to be minimally invasive: it changes the pilot's command only as much as needed to avoid a collision, and never adds motion the pilot didn't ask for. It never steers with commands of its own; it only limits the part of the pilot's command heading into obstacles. Because the rest of the command is kept, the drone can still end up curving around an obstacle, as in the demo.

**Obstacles as points.** Each obstacle is represented as a set of small, evenly spaced points, much like the points a depth camera produces. Every point is handled separately, so any shape works the same way.

**Closing speed.** For obstacle point $i$, let $\hat d_i$ be the unit vector from the drone to the point and $d_i$ its distance. With $\vec v$ the drone's velocity, its closing speed toward the point is

$$
v_{\parallel,i} = \hat d_i \cdot \vec v
$$

It's positive when the drone is moving toward the point, and zero or negative when moving sideways or away. By design, the filter only restricts motion toward points; moving sideways or away from a point is never limited.

**The closing speed limit.** Each point has a safety buffer of radius $b$ around it. The drone should never enter it, so even a late or imperfect correction ends in the buffer, not in the obstacle. Neighbouring buffers overlap, so the drone never mistakes the spaces between points for gaps it could fly through. At its current closing speed, the drone would reach a point's buffer in $(d_i - b)/v_{\parallel,i}$ seconds. The time-to-buffer threshold $T$ is the minimum that time is allowed to be:

$$
\frac{d_i - b}{v_{\parallel,i}} \;\ge\; T
\quad\Longleftrightarrow\quad
v_{\parallel,i} \;\le\; \frac{d_i - b}{T}
$$

The largest closing speed that still satisfies this, where the inequality becomes an equality, is the point's closing speed limit:

$$
v^{\max}_{\parallel,i} = \frac{d_i - b}{T}
$$

For points the drone is heading toward, their limits are large when those points are far away, so they rarely restrict the pilot's command. Closer in, the limits shrink, so the drone's approach toward them will slow smoothly.

**Inside the buffer**, $d_i - b$ is negative, which would make the limit negative. A negative limit would result in a velocity that forces the drone away from the point, pushing it back out of the buffer, which the pilot never commanded. To keep the pilot in control, the limit is clamped at zero instead: inside the buffer, the drone can't get any closer, but the pilot is free to move sideways relative to the point, or away from it, without being pushed. The full rule, for every point at once:

$$
v_{\parallel,i} \;\le\; v^{\max}_{\parallel,i} = \max\!\left(0,\ \frac{d_i - b}{T}\right) \quad \text{for all } i
$$

**Solving it.** The filter starts from the pilot's command and finds the point whose closing speed limit is most exceeded. It splits the velocity into the part toward that point and the part perpendicular to it:

$$
\vec v_{\parallel,i} = v_{\parallel,i}\,\hat d_i,
\qquad
\vec v_\perp = \vec v - \vec v_{\parallel,i}
$$

It keeps the perpendicular part as it is, and cuts the closing speed down to the limit $v^{\max}_{\parallel,i}$, giving a new velocity toward the point:

$$
\vec v^{\,\text{new}}_{\parallel,i} = v^{\max}_{\parallel,i}\,\hat d_i
$$

The new velocity is the unchanged perpendicular part plus this new part toward the point:

$$
\vec v_{\text{new}} = \vec v_\perp + \vec v^{\,\text{new}}_{\parallel,i}
$$

Point $i$'s closing speed limit was exceeded, so $0 \le v^{\max}_{\parallel,i} < v_{\parallel,i}$. Because the two parts are perpendicular, Pythagoras then shows the new velocity is always slower than before:

$$
\lVert \vec v_{\text{new}} \rVert^2 = \lVert \vec v_\perp \rVert^2 + \left(v^{\max}_{\parallel,i}\right)^2 \;<\; \lVert \vec v_\perp \rVert^2 + v_{\parallel,i}^2 = \lVert \vec v \rVert^2
$$

Fixing one point can change the closing speed toward others, so limits that were previously met can become exceeded. The filter therefore re-checks every point and repeats until all limits are satisfied. Each correction only reduces the speed toward a point; the perpendicular part is kept exactly as it was, never sped up. So the overall speed never increases: the result is never faster than the pilot's command. If the solver can't find a safe velocity within a fixed number of passes, it stops and returns zero velocity, which satisfies every limit, so the solver always finishes mid-flight. The stop only lasts one step: the next step starts again from the pilot's latest command, so the pilot is never locked out.

This is a simple form of a **control barrier function (CBF) safety filter**, solved by iterative projection rather than a quadratic-programming solver.

## What the simulator models

**Obstacles.** Walls are built as rows of evenly spaced points between two corners, and polygons are built from any number of corners, closed automatically. Points are spaced well under $2b$ apart, so neighbouring buffers overlap and the drone can't slip between them.

**Pilots.** A pilot is any function that takes the time and returns a commanded velocity, standing in for a human on the remote. Three are included: straight ahead, diagonal, and forward then right after 5 s.

**Sensor.** Each step, the true obstacle passes through a simulated depth sensor before the filter sees it:
- **Noise:** each point is moved nearer or farther along its line of sight, like a depth camera's distance error, with standard deviation $\sigma_i = \sigma_0 + k d_i$. The error grows with distance, so distant points are less precise. Sideways error is assumed to be zero, mimicking real depth sensors, whose error is mostly in the measured distance rather than the direction. The noise is seeded, so runs are repeatable.
- **Field of view and range:** the camera faces the commanded direction (keeping its last direction when the command is zero) and only sees points within its viewing angle and maximum range.
- **Delay:** the filter receives the snapshot (position and visible readings) from a set time ago, rounded to whole time steps, while the drone keeps moving from its true position.

**Safety filter.** The multi-point filter described above, applied to every visible point each step. It's passed into the simulation as a function, so a different filter (for example a QP-based one) can be swapped in without touching the simulation loop.

**Influence.** Each step, the filter also reports which points shaped its result: a point counts as influential if the final velocity sits exactly on its limit. Equivalently, removing that point would change the filtered velocity. Points that were violated by the command but fixed for free when a neighbouring point was fixed are not influential, because removing them wouldn't change the filtered velocity.

**Simulation and plots.** The flight runs in fixed time steps, with the drone moving at the filtered velocity each step. Everything is recorded and shown as a static plot or an animation (optionally saved as a GIF), with ground truth, the drone's view, and commanded vs filtered velocity side by side. Two sensor presets are included: ideal (perfect sensing) and realistic.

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

## Known limitations

- **2D only:** the drone is modelled as a point mass that reaches the filtered velocity instantly and turns instantly to face its command.
- **No occlusion:** points behind other surfaces still count as visible if they're within the field of view and range. Hidden points are farther away than the visible face, so their limits are rarely active, which the influence plot confirms.
- **Radial-only noise:** no sideways error, and noise is independent from step to step.
- **Speed is not preserved:** when the filter cuts the closing speed, the remaining sideways speed is left as it is rather than scaled up to the commanded speed. This is deliberate (adding speed near obstacles would be both less safe and less predictable for the pilot), but it means the drone slows down when sliding along walls.
- **Iterative projection:** it finds a safe velocity, but not always the closest safe velocity to the command; a QP solver would give the exact optimum. I chose it to build the solver from scratch and understand every step, and because it's simple, dependency-free and cheap enough to run onboard small hardware. Comparing it against a QP is listed under next steps.

## Next steps

- Move the filter into 3D in Gazebo with PX4 SITL, then onto the real drone.
- Possible extensions here: compare against a QP solver (e.g. CVXPY) on closeness to the command and run time, and add automated tests for key properties (e.g. the output is never faster than the command).

## Development history

The simulator was built up in stages, each adding one piece of realism or capability:

1. A single obstacle point, then walls as rows of points.
2. A filter that only reacted to the closest point. Simple, but it could leak through walls, especially at corners: fixing only the closest point could leave the drone heading into neighbouring points it ignored.
3. The multi-point filter, checking every point at once, which stopped the leaks.
4. Boxes, later generalised to arbitrary polygons.
5. Sensor noise, then field of view and range, then delay.
6. The influence mask, showing which points actually shaped each command.
7. An animation of the flight, alongside the static plot used from the start.