"""Simulation: the digital twin (Phase 1, iterations S1-S3).

* ``drone_sim.py``    — three target profiles, Dubins-style trajectories
* ``platform_sim.py`` — second-order actuator with speed/accel limits + lag
* ``sensor_sim.py``   — 3D->bbox projection, centroid/size noise, latency, FOV cull
* ``visualizer.py``   — 2D/3D display

The sim implementations satisfy the same Protocols in ``skyeye.core.interfaces`` as
the hardware ones, so control code is unchanged across them.
"""
