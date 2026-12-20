"""ROS-independent planar constant-velocity Kalman filter."""

import numpy as np


class HumanMotionKalman:
    def __init__(
        self,
        position_std=0.15,
        acceleration_std=0.7,
        initial_velocity_std=1.0,
    ):
        # Initial tuning values, not calibrated sensor specifications.
        # position_std: m, > 0; larger values trust position measurements less.
        # acceleration_std: m/s^2, > 0; larger values follow motion changes faster.
        # initial_velocity_std: m/s, > 0; uncertainty of a newly created track.
        values = (
            position_std, acceleration_std, initial_velocity_std)
        if not all(np.isfinite(v) and v > 0.0 for v in values):
            raise ValueError("Standard deviations must be finite and positive")

        self.position_std = float(position_std)
        self.acceleration_std = float(acceleration_std)
        self.initial_velocity_std = float(initial_velocity_std)

        self.H = np.array([
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
        ])
        self.R = np.eye(2) * self.position_std**2
        self.reset()

    def reset(self):
        """Discard state when the tracked person's identity is reset."""
        self.state = None
        self.P = None
        self.filter_stamp = None
        self.last_observed_stamp = None

    @staticmethod
    def _validate_stamp(stamp):
        stamp = float(stamp)
        if not np.isfinite(stamp):
            raise ValueError("Timestamp must be finite")
        return stamp

    def predict_to(self, stamp):
        """Predict to an absolute timestamp in seconds, without a measurement."""
        stamp = self._validate_stamp(stamp)
        if self.state is None:
            return False

        dt = stamp - self.filter_stamp
        if dt <= 0.0:
            return False

        F = np.array([
            [1.0, 0.0, dt, 0.0],
            [0.0, 1.0, 0.0, dt],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ])

        # Independent random accelerations, constant within this interval.
        # Recompute Q for the actual interval between sensor timestamps.
        G = np.array([
            [0.5 * dt**2, 0.0],
            [0.0, 0.5 * dt**2],
            [dt, 0.0],
            [0.0, dt],
        ])
        Q = self.acceleration_std**2 * (G @ G.T)

        self.state = F @ self.state
        self.P = F @ self.P @ F.T + Q
        self.P = 0.5 * (self.P + self.P.T)
        self.filter_stamp = stamp
        return True

    def update(self, x, y, stamp):
        """Correct with a measured position in one fixed frame, in metres."""
        stamp = self._validate_stamp(stamp)
        measurement = np.array([x, y], dtype=float)
        if not np.all(np.isfinite(measurement)):
            raise ValueError("Position measurement must be finite")

        if self.state is None:
            self.state = np.array([x, y, 0.0, 0.0], dtype=float)
            self.P = np.diag([
                self.position_std**2,
                self.position_std**2,
                self.initial_velocity_std**2,
                self.initial_velocity_std**2,
            ])
            self.filter_stamp = stamp
            self.last_observed_stamp = stamp
            return True

        # Never use duplicate observations or correct a newer state with old data.
        if (
            stamp <= self.last_observed_stamp
            or stamp < self.filter_stamp
        ):
            return False

        self.predict_to(stamp)

        innovation = measurement - self.H @ self.state
        S = self.H @ self.P @ self.H.T + self.R
        PHt = self.P @ self.H.T
        K = np.linalg.solve(S, PHt.T).T

        self.state = self.state + K @ innovation

        # Joseph form preserves covariance stability during repeated updates.
        A = np.eye(4) - K @ self.H
        self.P = A @ self.P @ A.T + K @ self.R @ K.T
        self.P = 0.5 * (self.P + self.P.T)
        self.last_observed_stamp = stamp
        return True

    @property
    def position(self):
        return None if self.state is None else self.state[:2].copy()

    @property
    def velocity(self):
        return None if self.state is None else self.state[2:].copy()


class HumanVelocityTracker:
    """Keep independent planar filters keyed by raw detector tracking identity."""

    def __init__(self, position_std=0.15, acceleration_std=0.7,
                 initial_velocity_std=1.0, reset_gap_s=1.0):
        if not np.isfinite(reset_gap_s) or reset_gap_s <= 0.0:
            raise ValueError("reset_gap_s must be finite and positive")
        self.parameters = dict(
            position_std=position_std, acceleration_std=acceleration_std,
            initial_velocity_std=initial_velocity_std)
        HumanMotionKalman(**self.parameters)  # Validate before processing images.
        self.reset_gap_s = float(reset_gap_s)
        self.filters = {}

    def clear(self):
        self.filters.clear()

    def retain(self, identities):
        """Forget expired identities even if their display slot is reused."""
        identities = set(identities)
        self.filters = {key: value for key, value in self.filters.items()
                        if key in identities}

    def update(self, identity, x, y, stamp):
        """Consume real fixed-frame observations only; return vx, vy, vz in m/s.

        Reset after a long observation gap rather than correcting a stale
        constant-velocity model. Planar navigation deliberately uses vz = 0.
        Duplicate/older measurements leave the previous estimate unchanged.
        """
        stamp = HumanMotionKalman._validate_stamp(stamp)
        if not np.all(np.isfinite([x, y])):
            raise ValueError("Position measurement must be finite")
        tracker = self.filters.get(identity)
        if (tracker is None or
                stamp - tracker.last_observed_stamp > self.reset_gap_s):
            tracker = HumanMotionKalman(**self.parameters)
            self.filters[identity] = tracker
        tracker.update(x, y, stamp)
        vx, vy = tracker.velocity
        return float(vx), float(vy), 0.0
