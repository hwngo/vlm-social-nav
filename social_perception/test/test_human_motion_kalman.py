"""Deterministic tests for planar human motion estimation."""

import sys
import unittest
from pathlib import Path

import numpy as np

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

from human_motion_kalman import HumanMotionKalman, HumanVelocityTracker


class HumanMotionKalmanTest(unittest.TestCase):
    def test_stationary_person(self):
        rng = np.random.default_rng(10)
        kf = HumanMotionKalman(position_std=0.10)
        speeds = []

        for stamp in np.arange(0.0, 20.0, 0.1):
            measurement = np.array([2.0, 1.0]) + rng.normal(0, 0.10, 2)
            kf.update(*measurement, stamp)
            if stamp >= 5.0:
                speeds.append(np.linalg.norm(kf.velocity))

        self.assertLess(float(np.mean(speeds)), 0.20)

    def test_constant_velocity(self):
        rng = np.random.default_rng(20)
        kf = HumanMotionKalman(position_std=0.10)
        expected = np.array([0.8, -0.3])
        errors = []

        for stamp in np.arange(0.0, 15.0, 0.1):
            measurement = expected * stamp + rng.normal(0, 0.10, 2)
            kf.update(*measurement, stamp)
            if stamp >= 5.0:
                errors.append(kf.velocity - expected)

        # Evaluate the settled interval rather than one noisy endpoint.
        # Bias alone can hide oscillations, so also bound per-axis RMSE.
        errors = np.asarray(errors)
        np.testing.assert_allclose(
            errors.mean(axis=0), np.zeros(2), atol=0.05, rtol=0.0)
        rmse = np.sqrt(np.mean(errors**2, axis=0))
        self.assertTrue(
            np.all(rmse < 0.15),
            msg=f"Velocity RMSE exceeds 0.15 m/s per axis: {rmse}")

    def test_missing_measurement(self):
        kf = HumanMotionKalman(position_std=0.10)

        for stamp in np.arange(0.0, 5.0, 0.1):
            kf.update(stamp, 0.0, stamp)

        previous_position = kf.position
        previous_velocity = kf.velocity
        previous_variance = kf.P[0, 0]
        last_observed = kf.last_observed_stamp
        target_stamp = kf.filter_stamp + 0.5

        self.assertTrue(kf.predict_to(target_stamp))

        np.testing.assert_allclose(
            kf.position,
            previous_position + previous_velocity * 0.5,
        )
        self.assertGreater(kf.P[0, 0], previous_variance)
        self.assertEqual(kf.last_observed_stamp, last_observed)

    def test_old_and_duplicate_measurements_are_ignored(self):
        kf = HumanMotionKalman()
        kf.update(0.0, 0.0, 1.0)
        previous_state = kf.state.copy()

        self.assertFalse(kf.update(100.0, 100.0, 1.0))
        self.assertFalse(kf.update(100.0, 100.0, 0.5))

        np.testing.assert_array_equal(kf.state, previous_state)

    def test_tracks_are_independent_and_resettable(self):
        first = HumanMotionKalman()
        second = HumanMotionKalman()

        for stamp in np.arange(0.0, 5.0, 0.1):
            first.update(stamp, 0.0, stamp)
            second.update(0.0, -stamp, stamp)

        self.assertGreater(first.velocity[0], 0.8)
        self.assertLess(second.velocity[1], -0.8)

        first.reset()
        self.assertIsNone(first.state)
        self.assertIsNotNone(second.state)

    def test_invalid_measurement_is_rejected(self):
        kf = HumanMotionKalman()
        with self.assertRaises(ValueError):
            kf.update(float("nan"), 0.0, 1.0)

    def test_walking_speeds_steady_across_rates(self):
        # Evaluate realistic walking speeds at 10 Hz, 5 Hz, and 2 Hz
        # (2 Hz approximates CPU YOLO perception intervals).
        rate_tolerances = (
            (0.1, 0.15),
            (0.2, 0.20),
            (0.5, 0.35),
        )
        for dt, max_mean_error in rate_tolerances:
            for speed in (0.6, 0.7, 0.8):
                with self.subTest(dt=dt, speed=speed):
                    rng = np.random.default_rng(int(speed * 100 + dt * 1000))
                    kf = HumanMotionKalman(position_std=0.10)
                    expected = np.array([speed, 0.0])
                    errors = []

                    for stamp in np.arange(0.0, 15.0, dt):
                        measurement = expected * stamp + rng.normal(0, 0.10, 2)
                        kf.update(*measurement, stamp)
                        if stamp >= 5.0:
                            errors.append(
                                np.linalg.norm(kf.velocity - expected))

                    self.assertLess(float(np.mean(errors)), max_mean_error)

    def test_walking_speeds_stop_response(self):
        for dt, max_lag in ((0.1, 1.0), (0.2, 1.0), (0.5, 1.5)):
            for speed in (0.6, 0.7, 0.8):
                with self.subTest(dt=dt, speed=speed):
                    kf = HumanMotionKalman(position_std=0.10)
                    stop_time = 6.0
                    settled_lag = None

                    for stamp in np.arange(0.0, 12.0, dt):
                        x = speed * min(stamp, stop_time)
                        kf.update(x, 0.0, stamp)
                        if (
                            stamp > stop_time
                            and settled_lag is None
                            and np.linalg.norm(kf.velocity) < 0.15
                        ):
                            settled_lag = stamp - stop_time

                    self.assertIsNotNone(settled_lag)
                    self.assertLessEqual(settled_lag, max_lag)

    def test_walking_speeds_turn_response(self):
        for dt, max_lag in ((0.1, 1.0), (0.2, 1.0), (0.5, 1.5)):
            for speed in (0.6, 0.7, 0.8):
                with self.subTest(dt=dt, speed=speed):
                    kf = HumanMotionKalman(position_std=0.10)
                    turn_time = 6.0
                    aligned_lag = None

                    for stamp in np.arange(0.0, 12.0, dt):
                        if stamp <= turn_time:
                            x, y = speed * stamp, 0.0
                        else:
                            x = speed * turn_time
                            y = speed * (stamp - turn_time)
                        kf.update(x, y, stamp)
                        if stamp > turn_time and aligned_lag is None:
                            vx, vy = kf.velocity
                            heading_deg = np.degrees(np.arctan2(vy, vx))
                            if abs(90.0 - heading_deg) < 15.0:
                                aligned_lag = stamp - turn_time

                    self.assertIsNotNone(aligned_lag)
                    self.assertLessEqual(aligned_lag, max_lag)

    def test_walking_speeds_missing_samples_and_recovery(self):
        for dt in (0.1, 0.2, 0.5):
            for speed in (0.6, 0.7, 0.8):
                with self.subTest(dt=dt, speed=speed):
                    kf = HumanMotionKalman(position_std=0.10)
                    gap_start = 4.0
                    gap_end = 5.0

                    for stamp in np.arange(0.0, gap_start + 1e-9, dt):
                        kf.update(speed * stamp, 0.0, stamp)

                    pre_gap_var = kf.P[0, 0]
                    last_observed = kf.last_observed_stamp

                    # Coast through missing detections without calling update().
                    self.assertTrue(kf.predict_to(gap_end))
                    self.assertGreater(kf.P[0, 0], pre_gap_var)
                    self.assertEqual(kf.last_observed_stamp, last_observed)

                    post_gap_var = kf.P[0, 0]
                    # Recover when observations resume after the gap.
                    for stamp in np.arange(gap_end + dt, 10.0, dt):
                        kf.update(speed * stamp, 0.0, stamp)

                    self.assertLess(kf.P[0, 0], post_gap_var)
                    np.testing.assert_allclose(
                        kf.velocity, [speed, 0.0], atol=0.10)


class HumanVelocityTrackerTest(unittest.TestCase):
    def test_raw_id_replacement_starts_with_zero_velocity(self):
        tracker = HumanVelocityTracker()
        for stamp in np.arange(0.0, 4.0, 0.1):
            velocity = tracker.update(101, 0.7 * stamp, 0.0, stamp)
        self.assertGreater(velocity[0], 0.6)
        self.assertEqual(tracker.update(202, 3.0, 0.0, 4.0), (0.0, 0.0, 0.0))

    def test_long_gap_reinitializes_but_short_gap_updates(self):
        tracker = HumanVelocityTracker(reset_gap_s=1.0)
        tracker.update(1, 0.0, 0.0, 0.0)
        self.assertGreater(tracker.update(1, 0.35, 0.0, 0.5)[0], 0.0)
        self.assertEqual(tracker.update(1, 5.0, 0.0, 2.0), (0.0, 0.0, 0.0))

    def test_duplicate_and_old_stamps_preserve_velocity(self):
        tracker = HumanVelocityTracker()
        tracker.update(1, 0.0, 0.0, 0.0)
        velocity = tracker.update(1, 0.35, 0.0, 0.5)
        self.assertEqual(tracker.update(1, 100.0, 0.0, 0.5), velocity)
        self.assertEqual(tracker.update(1, 100.0, 0.0, 0.2), velocity)

    def test_expiration_and_scene_reset_forget_motion(self):
        tracker = HumanVelocityTracker()
        tracker.update(1, 0.0, 0.0, 0.0)
        tracker.update(2, 0.0, 1.0, 0.0)
        tracker.retain({2})
        self.assertEqual(set(tracker.filters), {2})
        self.assertEqual(tracker.update(1, 5.0, 0.0, 0.5), (0.0, 0.0, 0.0))
        tracker.clear()
        self.assertFalse(tracker.filters)


if __name__ == "__main__":
    unittest.main()
