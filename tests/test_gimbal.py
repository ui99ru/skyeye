"""Guidance laws (iteration S4d).

PBVS aims exactly at a world point; IBVS drives a fixed target to the frame
centre and holds a centred target steady; feedforward shifts the IBVS command.
"""

import numpy as np
import pytest

from skyeye.core.geometry import CameraModel, world_to_angles, world_to_pixel
from skyeye.platform.gimbal import IBVSGuidance, PBVSGuidance

DT = 1.0 / 60.0
CAM = CameraModel.from_fov(1920, 1080, hfov_deg=66.0)


def test_pbvs_aims_at_world_point():
    point = np.array([5.0, 30.0, 2.0])
    pan, tilt = PBVSGuidance().command(point)
    exp_pan, exp_tilt, _ = world_to_angles(point)
    assert (pan, tilt) == pytest.approx((exp_pan, exp_tilt))


def test_pbvs_lead_aims_ahead_of_current():
    # a target moving east: the lead point is further east -> larger pan
    current = np.array([0.0, 30.0, 0.0])
    lead = np.array([3.0, 30.0, 0.0])
    pan_now, _ = PBVSGuidance().command(current)
    pan_lead, _ = PBVSGuidance().command(lead)
    assert pan_lead > pan_now


def test_ibvs_centred_target_holds_still():
    g = IBVSGuidance(CAM, DT)
    centre = (CAM.cx, CAM.cy)
    pan, tilt = g.command(centre, 0.3, 0.1)
    assert (pan, tilt) == pytest.approx((0.3, 0.1), abs=1e-9)


def test_ibvs_drives_target_to_centre():
    # fixed off-axis world target; close the loop projecting it each step
    target = np.array([5.0, 30.0, 2.0])
    pan, tilt = 0.0, 0.0
    g = IBVSGuidance(CAM, DT, kp=0.5, ki=0.0, kd=0.0)
    for _ in range(100):
        px, py = world_to_pixel(target, pan, tilt, CAM)
        pan, tilt = g.command((px, py), pan, tilt)
    px, py = world_to_pixel(target, pan, tilt, CAM)
    assert abs(px - CAM.cx) < 2.0 and abs(py - CAM.cy) < 2.0


def test_ibvs_error_decreases_monotonically():
    target = np.array([6.0, 25.0, -3.0])
    pan, tilt = 0.0, 0.0
    g = IBVSGuidance(CAM, DT, kp=0.5, ki=0.0, kd=0.0)
    errs = []
    for _ in range(40):
        px, py = world_to_pixel(target, pan, tilt, CAM)
        errs.append(np.hypot(px - CAM.cx, py - CAM.cy))
        pan, tilt = g.command((px, py), pan, tilt)
    errs = np.array(errs)
    assert np.all(np.diff(errs) < 1e-6)  # never grows
    assert errs[-1] < 0.05 * errs[0]     # converges


def test_ibvs_feedforward_shifts_command():
    g = IBVSGuidance(CAM, DT)
    centre = (CAM.cx, CAM.cy)
    base = g.command(centre, 0.0, 0.0)
    g.reset()
    led = g.command(centre, 0.0, 0.0, feedforward=(0.02, -0.01))
    assert led[0] == pytest.approx(base[0] + 0.02)
    assert led[1] == pytest.approx(base[1] - 0.01)
