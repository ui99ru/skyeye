"""Coordinate frames and the transforms between them (plan section 1).

Three frames, fixed once for the whole project:

* **World (ENU)** — east, north, up; origin at the platform mount. The target
  lives here. Arrays are ``np.array([east, north, up])`` in metres.
* **Platform** — ``(pan, tilt)`` in radians. ``pan`` is a compass azimuth
  measured clockwise from north toward east; ``tilt`` is elevation above the
  horizon (positive up). At ``(0, 0)`` the optical axis points due north.
* **Image** — pixels, principal point ``(cx, cy)``; OpenCV pinhole convention
  (camera axes: x right, y down, z forward along the optical axis).

All transforms live here so the conventions exist in exactly one place. The
round-trip identities (world -> angles -> world, world -> pixel -> world) are
unit-tested in ``tests/test_geometry.py``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

Vec3 = np.ndarray


@dataclass(frozen=True)
class CameraModel:
    """Pinhole intrinsics."""

    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int

    @classmethod
    def from_fov(cls, width: int, height: int, hfov_deg: float) -> CameraModel:
        """Build from horizontal field of view, assuming square pixels."""
        fx = (width / 2.0) / np.tan(np.radians(hfov_deg) / 2.0)
        return cls(fx=fx, fy=fx, cx=width / 2.0, cy=height / 2.0, width=width, height=height)


# --- World <-> Platform angles ------------------------------------------------


def world_to_angles(point: Vec3) -> tuple[float, float, float]:
    """World ENU point -> ``(pan, tilt, range_m)``.

    ``pan`` azimuth clockwise from north; ``tilt`` elevation above horizon.
    """
    e, n, u = float(point[0]), float(point[1]), float(point[2])
    pan = np.arctan2(e, n)
    tilt = np.arctan2(u, np.hypot(e, n))
    rng = float(np.linalg.norm(point))
    return pan, tilt, rng


def angles_to_world(pan: float, tilt: float, rng: float) -> Vec3:
    """``(pan, tilt, range_m)`` -> world ENU point. Inverse of ``world_to_angles``."""
    e = rng * np.sin(pan) * np.cos(tilt)
    n = rng * np.cos(pan) * np.cos(tilt)
    u = rng * np.sin(tilt)
    return np.array([e, n, u])


# --- Camera basis -------------------------------------------------------------


def camera_basis(pan: float, tilt: float) -> tuple[Vec3, Vec3, Vec3]:
    """Right/down/forward unit vectors of the camera, expressed in world ENU.

    ``forward`` is the optical axis; ``right``/``down`` complete an orthonormal
    OpenCV-style basis. Degenerates near tilt = +-90 deg (axis parallel to up),
    where ``right`` is pinned to east.
    """
    forward = np.array(
        [
            np.sin(pan) * np.cos(tilt),
            np.cos(pan) * np.cos(tilt),
            np.sin(tilt),
        ]
    )
    up = np.array([0.0, 0.0, 1.0])
    right = np.cross(forward, up)
    nr = np.linalg.norm(right)
    if nr < 1e-9:  # looking straight up/down — choose east as right
        right = np.array([1.0, 0.0, 0.0])
    else:
        right = right / nr
    down = np.cross(forward, right)
    return right, down, forward


# --- World <-> Image ----------------------------------------------------------


def world_to_pixel(point: Vec3, pan: float, tilt: float, cam: CameraModel) -> tuple[float, float]:
    """Project a world ENU point into pixels for a camera pointed at ``(pan, tilt)``.

    Raises ``ValueError`` if the point is behind the camera.
    """
    right, down, forward = camera_basis(pan, tilt)
    xc = float(point @ right)
    yc = float(point @ down)
    zc = float(point @ forward)
    if zc <= 0.0:
        raise ValueError("point is behind the camera (zc <= 0)")
    px = cam.cx + cam.fx * xc / zc
    py = cam.cy + cam.fy * yc / zc
    return px, py


def pixel_range_to_world(
    px: float, py: float, rng: float, pan: float, tilt: float, cam: CameraModel
) -> Vec3:
    """Back-project a pixel at known range into a world ENU point.

    Inverse of ``world_to_pixel`` when ``rng`` is the true distance to the point.
    """
    right, down, forward = camera_basis(pan, tilt)
    xc = (px - cam.cx) / cam.fx
    yc = (py - cam.cy) / cam.fy
    direction = xc * right + yc * down + forward
    direction = direction / np.linalg.norm(direction)
    return rng * direction
