"""Deterministic recorder accounting and ROS adapter tests without a live graph."""

import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch


SCRIPTS = Path(__file__).resolve().parents[1] / 'scripts'
sys.path.insert(0, str(SCRIPTS))
from experiment_metrics_core import Trial

SPEC = importlib.util.spec_from_file_location(
    'experiment_recorder_test', SCRIPTS / 'experiment_metrics.py')
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class TrialTest(unittest.TestCase):
    def trial(self):
        return Trial(1, 'rl', 'walking', 100.0, 0.0, 'map', 2.0, 0.0, 0.5)

    def test_no_person_does_not_become_zero_clearance(self):
        trial = self.trial()
        row = trial.finish(5.0, 'reached')
        self.assertTrue(row['success'])
        self.assertEqual(row['min_observed_center_distance_m'], '')
        self.assertEqual(row['observed_fraction'], 0.0)

    def test_empty_frame_stops_coverage_and_stale_values_do_not_set_minimum(self):
        trial = self.trial()
        trial.observe(1.0, 0.1, [2.0, 1.2])
        trial.observe(1.2, 0.0, [])
        trial.observe(2.0, 1.0, [0.01])
        row = trial.finish(4.0, 'reached')
        self.assertAlmostEqual(row['min_observed_center_distance_m'], 1.2)
        self.assertAlmostEqual(row['observed_time_s'], 0.2)
        self.assertAlmostEqual(row['observed_fraction'], 0.05)
        self.assertEqual(row['distance_samples'], 1)

    def test_stream_loss_cannot_extend_coverage_indefinitely(self):
        trial = self.trial()
        trial.observe(1.0, 0.2, [1.0])
        row = trial.finish(10.0, 'timeout')
        self.assertAlmostEqual(row['observed_time_s'], 0.3)
        self.assertFalse(row['success'])
        self.assertEqual(row['time_to_goal_s'], '')

    def test_bad_samples_never_replace_valid_minimum(self):
        trial = self.trial()
        trial.observe(1.0, 0.0, [float('nan'), float('inf'), -1.0])
        trial.observe(2.0, -0.1, [0.01])
        trial.observe(3.0, 0.0, [0.8])
        self.assertEqual(trial.finish(4.0, 'reached')['min_observed_center_distance_m'], 0.8)

    def test_interruption_is_explicit_and_preserves_partial_data(self):
        for outcome in ('recorder_stopped', 'superseded'):
            trial = self.trial()
            trial.observe(1.0, 0.0, [0.8])
            row = trial.finish(2.0, outcome)
            self.assertTrue(row['interrupted'])
            self.assertFalse(row['success'])
            self.assertEqual(row['time_to_goal_s'], '')
            self.assertEqual(row['min_observed_center_distance_m'], 0.8)
            self.assertEqual(row['elapsed_s'], 2.0)

    def test_timeout_and_controller_failure_are_evaluated_failures(self):
        for outcome in ('timeout', 'controller_failure'):
            row = self.trial().finish(2.0, outcome)
            self.assertFalse(row['interrupted'])
            self.assertFalse(row['success'])


class AdapterTest(unittest.TestCase):
    def test_interrupted_row_is_saved_and_excluded_from_evaluated_totals(self):
        with tempfile.TemporaryDirectory() as directory:
            node = NS(
                trial=Trial(1, 'rl', 'walking', 100, 0, 'map', 2, 0, 0.5),
                recorded=0, evaluated=0, interrupted=0, successes=0,
                directory=Path(directory), summary_writer=NS(writerow=Mock()),
                event=Mock(), result_pub=NS(publish=Mock()), flush=Mock(),
                get_logger=lambda: NS(info=Mock(), warn=Mock()))
            node.save_totals = lambda: MODULE.ExperimentMetrics.save_totals(node)
            with patch.object(MODULE.time, 'monotonic', return_value=2.0):
                MODULE.ExperimentMetrics.finish(node, 'recorder_stopped', 'shutdown')
            row = node.summary_writer.writerow.call_args.args[0]
            self.assertTrue(row['interrupted'])
            self.assertIsNone(node.trial)
            totals = json.loads((Path(directory) / 'totals.json').read_text())
            self.assertEqual(totals, dict(
                trials=1, interrupted_trials=1, evaluated_trials=0,
                successes=0, success_rate=None))

            node.trial = Trial(2, 'rl', 'walking', 102, 2, 'map', 2, 0, 0.5)
            with patch.object(MODULE.time, 'monotonic', return_value=4.0):
                MODULE.ExperimentMetrics.finish(node, 'reached', 'arrival')
            self.assertFalse(node.summary_writer.writerow.call_args.args[0]['interrupted'])
            totals = json.loads((Path(directory) / 'totals.json').read_text())
            self.assertEqual(totals['success_rate'], 1.0)
            self.assertEqual(totals['trials'], 2)
            self.assertEqual(totals['evaluated_trials'], 1)

    def test_close_marks_only_active_trial_and_is_idempotent(self):
        node = NS(closed=False, trial=object(), finish=Mock(), bag=None,
                  bag_log=None, handles=[])
        MODULE.ExperimentMetrics.close(node)
        MODULE.ExperimentMetrics.close(node)
        node.finish.assert_called_once_with('recorder_stopped', 'recorder exited during trial')
        node = NS(closed=False, trial=None, finish=Mock(), bag=None,
                  bag_log=None, handles=[])
        MODULE.ExperimentMetrics.close(node)
        node.finish.assert_not_called()

    def test_completion_uses_correct_controller_and_rejects_old_logs(self):
        node = NS(trial=NS(row={'start_ros_s': 100.0}),
                  args=NS(pipeline='rl'), finish=Mock())
        for name, stamp, message in (
            ('vlm_dwa_replanner', 101, 'Nav2 task completed.'),
            ('social_rl_agent', 99, 'goal reached'),
            ('social_rl_agent', 101, 'waiting for scan'),
        ):
            MODULE.ExperimentMetrics.on_log(
                node, NS(name=name, stamp=NS(sec=stamp, nanosec=0), msg=message, level=20))
        node.finish.assert_not_called()
        MODULE.ExperimentMetrics.on_log(node, NS(
            name='social_rl_agent', stamp=NS(sec=101, nanosec=0),
            msg='goal reached', level=20))
        node.finish.assert_called_once_with('reached', 'goal reached')

    def test_only_current_detection_ids_are_measured_at_camera_stamp(self):
        stamp = NS(sec=101, nanosec=0)
        person = lambda pid, x, y: NS(id=pid, pose=NS(position=NS(x=x, y=y, z=0.0)))
        people = NS(header=NS(stamp=stamp, frame_id='map'), people=[
            person('visible', 4.0, 4.0), person('coasted', 0.0, 0.0)])
        observations = NS(people=[NS(id='visible')])
        # Robot origin is at (1, 0) in map: observed distance must be 5 m.
        transform = NS(transform=NS(
            rotation=NS(x=0.0, y=0.0, z=0.0, w=1.0),
            translation=NS(x=-1.0, y=0.0, z=0.0)))
        trial = Trial(1, 'rl', 'walking', 100.0, 0.0, 'map', 9, 0, 0.5)
        node = NS(
            trial=trial, args=NS(base_frame='base_footprint', max_age=0.5),
            get_clock=lambda: NS(now=lambda: NS(nanoseconds=101_100_000_000)),
            buffer=NS(lookup_transform=Mock(return_value=transform)),
            samples_writer=NS(writerow=Mock()), flush=Mock())
        # Use a real builtin_interfaces stamp for Time.from_msg().
        people.header.stamp = MODULE.People().header.stamp
        people.header.stamp.sec = 101
        with patch.object(MODULE.time, 'monotonic', return_value=1.1):
            MODULE.ExperimentMetrics.measure_frame(node, 101_000_000_000, people, observations)
        self.assertEqual(trial.minimum, 5.0)
        self.assertEqual(node.samples_writer.writerow.call_args.args[0]['valid_count'], 1)
        lookup_stamp = node.buffer.lookup_transform.call_args.args[2]
        self.assertEqual(lookup_stamp.nanoseconds, 101_000_000_000)

    def test_frames_match_by_exact_stamp_regardless_of_arrival_order(self):
        node = NS(people_cache={2: 'p2', 1: 'p1'}, observation_cache={1: 'o1'}, pending={})
        MODULE.ExperimentMetrics.queue_frame(node, 2)
        self.assertEqual(node.pending, {})
        MODULE.ExperimentMetrics.queue_frame(node, 1)
        self.assertEqual(node.pending, {1: ('p1', 'o1')})


if __name__ == '__main__':
    unittest.main()
