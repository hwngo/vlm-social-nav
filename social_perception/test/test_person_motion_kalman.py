"""Deterministic regression tests for PersonMotionKalman."""

import importlib.util
import math
from pathlib import Path
import random
import sys
import unittest


SCRIPT = Path(__file__).resolve().parents[1] / 'scripts' / 'social_vlm_perception.py'
SPEC = importlib.util.spec_from_file_location('perception_kalman_under_test', SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)

PersonMotionKalman = MODULE.PersonMotionKalman


class PersonMotionKalmanTest(unittest.TestCase):
    """Verify planar Kalman velocity estimation, gating, and identity reset."""

    def test_constant_velocity_irregular_timestamps_converges(self):
        true_vx, true_vy = 1.2, -0.4
        dt_sequence = [0.08, 0.14, 0.05, 0.21, 0.11, 0.09, 0.17, 0.12, 0.07, 0.15]
        stamp = 100.0
        kf = PersonMotionKalman((0.0, 0.0), stamp)

        for dt in dt_sequence:
            stamp += dt
            elapsed = stamp - 100.0
            accepted = kf.update((true_vx * elapsed, true_vy * elapsed), stamp)
            self.assertTrue(accepted)

        self.assertAlmostEqual(kf.state[2], true_vx, delta=0.08)
        self.assertAlmostEqual(kf.state[3], true_vy, delta=0.08)

    def test_noisy_positions_reduce_velocity_error_vs_finite_difference(self):
        rng = random.Random(42)
        true_vx, true_vy = 0.9, 0.3
        dt = 0.10
        noise_std = 0.08
        stamp = 10.0

        noisy_points = []
        for idx in range(25):
            t = idx * dt
            px = true_vx * t + rng.gauss(0.0, noise_std)
            py = true_vy * t + rng.gauss(0.0, noise_std)
            noisy_points.append((stamp + t, (px, py)))

        kf = PersonMotionKalman(noisy_points[0][1], noisy_points[0][0])
        kf_errors = []
        fd_errors = []

        for idx in range(1, len(noisy_points)):
            t_cur, pt_cur = noisy_points[idx]
            t_prev, pt_prev = noisy_points[idx - 1]
            self.assertTrue(kf.update(pt_cur, t_cur))

            fd_vx = (pt_cur[0] - pt_prev[0]) / (t_cur - t_prev)
            fd_vy = (pt_cur[1] - pt_prev[1]) / (t_cur - t_prev)

            if idx >= 5:
                kf_err = math.hypot(kf.state[2] - true_vx, kf.state[3] - true_vy)
                fd_err = math.hypot(fd_vx - true_vx, fd_vy - true_vy)
                kf_errors.append(kf_err)
                fd_errors.append(fd_err)

        mean_kf_err = sum(kf_errors) / len(kf_errors)
        mean_fd_err = sum(fd_errors) / len(fd_errors)
        self.assertLess(mean_kf_err, mean_fd_err * 0.5)

    def test_outlier_jump_is_rejected_without_advancing_state(self):
        kf = PersonMotionKalman((0.0, 0.0), 1.0)
        for idx in range(1, 6):
            self.assertTrue(kf.update((1.0 * idx * 0.1, 0.0), 1.0 + idx * 0.1))

        saved_state = kf.state.copy()
        saved_stamp = kf.stamp

        accepted = kf.update((8.0, -5.0), 1.6)
        self.assertFalse(accepted)
        self.assertEqual(kf.stamp, saved_stamp)
        self.assertTrue((kf.state == saved_state).all())

    def test_duplicate_or_older_timestamp_does_not_update(self):
        kf = PersonMotionKalman((0.5, 1.0), 20.0)
        self.assertTrue(kf.update((0.6, 1.0), 20.1))

        saved_state = kf.state.copy()
        saved_stamp = kf.stamp

        self.assertFalse(kf.update((0.7, 1.0), 20.1))
        self.assertFalse(kf.update((0.7, 1.0), 20.05))
        self.assertEqual(kf.stamp, saved_stamp)
        self.assertTrue((kf.state == saved_state).all())

    def test_stop_and_turn_tracks_new_motion_without_permanent_rejection(self):
        kf = PersonMotionKalman((0.0, 0.0), 0.0)
        t = 0.0
        x, y = 0.0, 0.0

        # Walk along +X at 1.0 m/s for 1.0 s.
        for _ in range(10):
            t += 0.1
            x += 0.1
            self.assertTrue(kf.update((x, y), t))

        # Stop for 0.6 s.
        for _ in range(6):
            t += 0.1
            self.assertTrue(kf.update((x, y), t))
        self.assertLess(math.hypot(kf.state[2], kf.state[3]), 0.25)

        # Turn 90 deg and walk along +Y at 1.0 m/s for 1.2 s.
        for _ in range(12):
            t += 0.1
            y += 0.1
            self.assertTrue(kf.update((x, y), t))
        self.assertAlmostEqual(kf.state[2], 0.0, delta=0.2)
        self.assertGreater(kf.state[3], 0.7)

    def test_raw_id_change_reinitializes_filter_without_old_velocity(self):
        tracks = {}
        display_id = 1

        # Person A (raw_id=10) builds +X velocity.
        raw_id_a = 10
        kf_a = PersonMotionKalman((0.0, 0.0), 1.0)
        for idx in range(1, 6):
            self.assertTrue(kf_a.update((0.12 * idx, 0.0), 1.0 + 0.1 * idx))
        self.assertGreater(kf_a.state[2], 0.8)
        tracks[display_id] = {'source_raw_id': raw_id_a, 'motion_filter': kf_a}

        # Display ID 1 is reassigned to Person B (raw_id=25).
        raw_id_b = 25
        prev = tracks.get(display_id)
        same_identity = prev is not None and prev.get('source_raw_id') == raw_id_b
        kf_b = prev.get('motion_filter') if same_identity else None
        if kf_b is None:
            kf_b = PersonMotionKalman((3.0, 2.0), 2.0)

        self.assertEqual(kf_b.state[0], 3.0)
        self.assertEqual(kf_b.state[1], 2.0)
        self.assertEqual(kf_b.state[2], 0.0)
        self.assertEqual(kf_b.state[3], 0.0)


if __name__ == '__main__':
    unittest.main()
