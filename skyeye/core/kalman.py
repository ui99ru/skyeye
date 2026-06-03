"""Kalman filter for target smoothing and prediction (Phase 1, iteration S4b).

The heart of the tracker. A linear Kalman filter over a kinematic state, used in
two configurations behind one class:

* **World frame** (``dim=3``) — state in ENU metres; fed by measurements lifted
  from pixel bearing + rangefinder distance. The natural frame for lead-aiming.
* **Image frame** (``dim=2``) — state in pixels; the fallback when no range is
  available, tracking the centroid directly in the image plane.

Two motion models:

* ``"cv"`` constant velocity — state ``[pos, vel]`` (``2*dim``). Robust default.
* ``"ca"`` constant acceleration — state ``[pos, vel, acc]`` (``3*dim``). Tracks
  a manoeuvring (turning) target with less lag, at the cost of more noise.

Process noise uses the standard continuous white-noise-acceleration (CV) and
white-noise-jerk (CA) discretisations, so a single ``process_std`` scalar
(acceleration PSD for CV, jerk PSD for CA) tunes responsiveness vs smoothness.

``predict_position(dt_ahead)`` extrapolates the current estimate forward — the
basis for lead aiming (S4c), where ``dt_ahead`` is the chain latency.
"""

from __future__ import annotations

import numpy as np


def _cv_matrices(dim: int, dt: float, q: float, r: float):
    ident = np.eye(dim)
    zero = np.zeros((dim, dim))
    f = np.block([[ident, dt * ident], [zero, ident]])
    h = np.block([ident, zero])
    qmat = q * np.block([
        [dt**3 / 3.0 * ident, dt**2 / 2.0 * ident],
        [dt**2 / 2.0 * ident, dt * ident],
    ])
    rmat = r * ident
    return f, h, qmat, rmat


def _ca_matrices(dim: int, dt: float, q: float, r: float):
    ident = np.eye(dim)
    zero = np.zeros((dim, dim))
    f = np.block([
        [ident, dt * ident, dt**2 / 2.0 * ident],
        [zero, ident, dt * ident],
        [zero, zero, ident],
    ])
    h = np.block([ident, zero, zero])
    qmat = q * np.block([
        [dt**5 / 20.0 * ident, dt**4 / 8.0 * ident, dt**3 / 6.0 * ident],
        [dt**4 / 8.0 * ident, dt**3 / 3.0 * ident, dt**2 / 2.0 * ident],
        [dt**3 / 6.0 * ident, dt**2 / 2.0 * ident, dt * ident],
    ])
    rmat = r * ident
    return f, h, qmat, rmat


class TargetKalman:
    """Linear Kalman filter over a CV or CA kinematic state.

    Measurements are position vectors of length ``dim`` (ENU metres or pixels).
    The filter self-initialises from the first measurement (position = z, higher
    derivatives = 0, large initial covariance).
    """

    def __init__(
        self,
        dim: int,
        dt: float,
        *,
        model: str = "cv",
        process_std: float = 1.0,
        meas_std: float = 1.0,
        init_cov: float = 1e3,
    ):
        if model not in ("cv", "ca"):
            raise ValueError(f"model must be 'cv' or 'ca', got {model!r}")
        self.dim = int(dim)
        self.dt = float(dt)
        self.model = model
        self.n_deriv = 2 if model == "cv" else 3  # blocks: pos,vel(,acc)

        q = float(process_std) ** 2
        r = float(meas_std) ** 2
        build = _cv_matrices if model == "cv" else _ca_matrices
        self.F, self.H, self.Q, self.R = build(self.dim, self.dt, q, r)

        n = self.dim * self.n_deriv
        self.x = np.zeros(n)
        self.P = np.eye(n) * float(init_cov)
        self._initialised = False

    # --- core ----------------------------------------------------------------

    def predict(self) -> None:
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q

    def update(self, z: np.ndarray) -> None:
        z = np.asarray(z, dtype=float)
        y = z - self.H @ self.x                      # innovation
        s = self.H @ self.P @ self.H.T + self.R
        k = self.P @ self.H.T @ np.linalg.inv(s)     # Kalman gain
        self.x = self.x + k @ y
        identity = np.eye(self.x.shape[0])
        self.P = (identity - k @ self.H) @ self.P

    def step(self, z: np.ndarray | None) -> np.ndarray:
        """One frame: predict, then update if a measurement is present.

        Returns the current position estimate. The first measurement initialises
        the state instead of running a predict/update cycle.
        """
        if z is not None and not self._initialised:
            self.x[: self.dim] = np.asarray(z, dtype=float)
            self._initialised = True
            return self.position
        self.predict()
        if z is not None:
            self.update(z)
        return self.position

    # --- views ----------------------------------------------------------------

    @property
    def initialised(self) -> bool:
        return self._initialised

    @property
    def position(self) -> np.ndarray:
        return self.x[: self.dim].copy()

    @property
    def velocity(self) -> np.ndarray:
        return self.x[self.dim : 2 * self.dim].copy()

    @property
    def acceleration(self) -> np.ndarray:
        if self.model != "ca":
            return np.zeros(self.dim)
        return self.x[2 * self.dim : 3 * self.dim].copy()

    def predict_position(self, dt_ahead: float) -> np.ndarray:
        """Extrapolate position ``dt_ahead`` seconds into the future.

        Constant-velocity (and, for the CA model, constant-acceleration)
        extrapolation of the current estimate — used for lead aiming.
        """
        pos = self.position + self.velocity * dt_ahead
        if self.model == "ca":
            pos = pos + 0.5 * self.acceleration * dt_ahead**2
        return pos
