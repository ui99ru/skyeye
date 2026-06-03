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

For manoeuvring targets, ``IMMFilter`` (change-order v2, C5) runs an Interacting
Multiple Model bank of {CV, coordinated-turn(+w), coordinated-turn(-w)} in the
2D image plane and tracks turns/weaves far better than a single CV filter.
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


# --- Maneuvering tracking: coordinated-turn + IMM (change-order v2, C5) -------
#
# 2D image-plane state [x, vx, y, vy]. A coordinated-turn (constant speed,
# constant turn rate omega) is LINEAR for a fixed omega, so an IMM with a bank
# of {CV, CT(+w), CT(-w)} stays a linear-Gaussian IMM (no EKF): each model is a
# plain Kalman filter, and the IMM mixes them by mode probability. This tracks a
# manoeuvring (turning/weaving) target far better than a single CV filter.

_H_XY = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]])


def _ct_transition(omega: float, dt: float) -> np.ndarray:
    """Coordinated-turn transition for state [x, vx, y, vy]; CV as omega -> 0."""
    if abs(omega) < 1e-6:
        return np.array([
            [1.0, dt, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, dt],
            [0.0, 0.0, 0.0, 1.0],
        ])
    w = omega
    s, c = np.sin(w * dt), np.cos(w * dt)
    return np.array([
        [1.0, s / w, 0.0, -(1.0 - c) / w],
        [0.0, c, 0.0, -s],
        [0.0, (1.0 - c) / w, 1.0, s / w],
        [0.0, s, 0.0, c],
    ])


def _q_xy(q: float, dt: float) -> np.ndarray:
    """White-noise-acceleration process noise for [x, vx, y, vy]."""
    block = q * np.array([[dt**3 / 3.0, dt**2 / 2.0], [dt**2 / 2.0, dt]])
    qmat = np.zeros((4, 4))
    qmat[:2, :2] = block
    qmat[2:, 2:] = block
    return qmat


class IMMFilter:
    """Interacting Multiple Model filter over {CV, CT(+w), CT(-w)} in 2D.

    Measurements are image-plane positions ``[x, y]`` (pixels). Self-initialises
    from the first measurement. ``position``/``velocity``/``predict_position``
    mirror :class:`TargetKalman` so it is a drop-in maneuvering tracker.
    """

    def __init__(
        self,
        dt: float,
        *,
        turn_rate_dps: float = 60.0,
        process_std: float = 2.0,
        ct_process_std: float = 8.0,
        meas_std: float = 2.0,
        init_cov: float = 1e3,
        stay_prob: float = 0.95,
    ):
        self.dt = float(dt)
        w = np.radians(turn_rate_dps)
        self.F = [_ct_transition(0.0, dt), _ct_transition(w, dt), _ct_transition(-w, dt)]
        self.Q = [
            _q_xy(process_std**2, dt),
            _q_xy(ct_process_std**2, dt),
            _q_xy(ct_process_std**2, dt),
        ]
        self.R = (meas_std**2) * np.eye(2)
        self.m = 3
        # Markov mode-transition matrix: stay on diagonal, rest shared.
        off = (1.0 - stay_prob) / (self.m - 1)
        self.Pi = np.full((self.m, self.m), off) + (stay_prob - off) * np.eye(self.m)

        self.mu = np.full(self.m, 1.0 / self.m)
        self.x = [np.zeros(4) for _ in range(self.m)]
        self.P = [np.eye(4) * init_cov for _ in range(self.m)]
        self._initialised = False

    @property
    def initialised(self) -> bool:
        return self._initialised

    def step(self, z: np.ndarray | None) -> np.ndarray:
        """One frame. ``z`` is ``[x, y]`` or ``None`` (predict-only)."""
        if z is not None and not self._initialised:
            for i in range(self.m):
                self.x[i] = np.array([z[0], 0.0, z[1], 0.0])
            self._initialised = True
            return self.position

        # 1. mixing
        cbar = self.Pi.T @ self.mu                       # predicted mode probs
        mix = (self.Pi * self.mu[:, None]) / np.where(cbar == 0, 1, cbar)[None, :]
        x0 = [sum(mix[i, j] * self.x[i] for i in range(self.m)) for j in range(self.m)]
        P0 = []
        for j in range(self.m):
            p = np.zeros((4, 4))
            for i in range(self.m):
                d = (self.x[i] - x0[j]).reshape(4, 1)
                p += mix[i, j] * (self.P[i] + d @ d.T)
            P0.append(p)

        # 2. model-matched Kalman predict (+ update if measured)
        likelihood = np.ones(self.m)
        for j in range(self.m):
            xp = self.F[j] @ x0[j]
            pp = self.F[j] @ P0[j] @ self.F[j].T + self.Q[j]
            if z is not None:
                y = np.asarray(z, float) - _H_XY @ xp
                s = _H_XY @ pp @ _H_XY.T + self.R
                k = pp @ _H_XY.T @ np.linalg.inv(s)
                xp = xp + k @ y
                pp = (np.eye(4) - k @ _H_XY) @ pp
                det = np.linalg.det(2.0 * np.pi * s)
                likelihood[j] = np.exp(-0.5 * y @ np.linalg.inv(s) @ y) / np.sqrt(det)
            self.x[j], self.P[j] = xp, pp

        # 3. mode probability update
        self.mu = cbar * likelihood
        total = self.mu.sum()
        self.mu = self.mu / total if total > 0 else np.full(self.m, 1.0 / self.m)

        return self.position

    # --- combined estimate ----------------------------------------------------

    def _combined(self) -> np.ndarray:
        return sum(self.mu[j] * self.x[j] for j in range(self.m))

    @property
    def position(self) -> np.ndarray:
        x = self._combined()
        return np.array([x[0], x[2]])

    @property
    def velocity(self) -> np.ndarray:
        x = self._combined()
        return np.array([x[1], x[3]])

    def predict_position(self, dt_ahead: float) -> np.ndarray:
        return self.position + self.velocity * dt_ahead
