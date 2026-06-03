"""Geometry round-trip identities (plan section 1 DoD).

The circular transforms are the guard rail against frame confusion:
world -> angles -> world and world -> pixel -> world must return the input.
"""

import numpy as np
import pytest

from skyeye.core.geometry import (
    CameraModel,
    angles_to_world,
    camera_basis,
    pixel_range_to_world,
    world_to_angles,
    world_to_pixel,
)

# Points in front of a north-pointing camera (positive north component).
SAMPLE_POINTS = [
    np.array([0.0, 30.0, 0.0]),     # due north, level
    np.array([5.0, 30.0, 2.0]),     # right + up
    np.array([-8.0, 20.0, -3.0]),   # left + down
    np.array([3.0, 40.0, 10.0]),    # high
    np.array([0.0, 15.0, 0.0]),     # close, on axis
]


@pytest.mark.parametrize("point", SAMPLE_POINTS)
def test_world_angles_roundtrip(point):
    pan, tilt, rng = world_to_angles(point)
    back = angles_to_world(pan, tilt, rng)
    assert np.allclose(back, point, atol=1e-9)


def test_known_directions():
    # pan=0, tilt=0 -> due north
    assert np.allclose(angles_to_world(0.0, 0.0, 1.0), [0.0, 1.0, 0.0], atol=1e-9)
    # pan=90deg -> east
    assert np.allclose(angles_to_world(np.pi / 2, 0.0, 1.0), [1.0, 0.0, 0.0], atol=1e-9)
    # tilt=90deg -> straight up
    assert np.allclose(angles_to_world(0.0, np.pi / 2, 1.0), [0.0, 0.0, 1.0], atol=1e-9)


def test_camera_basis_orthonormal():
    for pan, tilt in [(0.0, 0.0), (0.5, 0.3), (-1.2, -0.4)]:
        r, d, f = camera_basis(pan, tilt)
        for v in (r, d, f):
            assert np.isclose(np.linalg.norm(v), 1.0, atol=1e-9)
        assert np.isclose(r @ d, 0.0, atol=1e-9)
        assert np.isclose(r @ f, 0.0, atol=1e-9)
        assert np.isclose(d @ f, 0.0, atol=1e-9)


@pytest.mark.parametrize("point", SAMPLE_POINTS)
def test_world_pixel_roundtrip(point):
    cam = CameraModel.from_fov(1920, 1080, hfov_deg=66.0)
    # Point the camera near the target so it lands inside the frame.
    pan, tilt, rng = world_to_angles(point)
    pan_cam, tilt_cam = pan * 0.9, tilt * 0.9  # slightly off-axis, still in FOV
    px, py = world_to_pixel(point, pan_cam, tilt_cam, cam)
    back = pixel_range_to_world(px, py, rng, pan_cam, tilt_cam, cam)
    assert np.allclose(back, point, atol=1e-6)


def test_optical_axis_projects_to_principal_point():
    cam = CameraModel.from_fov(1920, 1080, hfov_deg=66.0)
    pan, tilt = 0.4, 0.2
    _, _, forward = camera_basis(pan, tilt)
    point = 25.0 * forward  # straight down the optical axis
    px, py = world_to_pixel(point, pan, tilt, cam)
    assert np.isclose(px, cam.cx, atol=1e-6)
    assert np.isclose(py, cam.cy, atol=1e-6)


def test_behind_camera_raises():
    cam = CameraModel.from_fov(1920, 1080, hfov_deg=66.0)
    behind = np.array([0.0, -10.0, 0.0])  # due south, camera faces north
    with pytest.raises(ValueError):
        world_to_pixel(behind, 0.0, 0.0, cam)
