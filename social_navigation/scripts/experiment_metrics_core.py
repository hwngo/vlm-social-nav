"""ROS-independent trial accounting for real-robot experiments."""

import math


SUMMARY_FIELDS = (
    'trial_id', 'pipeline', 'scenario', 'start_ros_s', 'goal_frame', 'goal_x_m',
    'goal_y_m', 'outcome', 'interrupted', 'success', 'elapsed_s', 'time_to_goal_s',
    'min_observed_center_distance_m', 'observed_time_s', 'observed_fraction',
    'distance_samples', 'reason',
    'no_between_violation_manual',
)


class Trial:
    """Accumulate actual detections; never invent positions after camera loss."""

    def __init__(self, trial_id, pipeline, scenario, start_ros, start_mono,
                 goal_frame, goal_x, goal_y, max_age):
        self.row = dict.fromkeys(SUMMARY_FIELDS, '')
        self.row.update(
            trial_id=trial_id, pipeline=pipeline, scenario=scenario,
            start_ros_s=start_ros, goal_frame=goal_frame, goal_x_m=goal_x,
            goal_y_m=goal_y,
            no_between_violation_manual='unknown')
        self.start_mono = start_mono
        self.max_age = max_age
        self.last_accounted = start_mono
        self.valid_until = start_mono
        self.observed_time = 0.0
        self.minimum = None
        self.samples = 0

    def advance(self, now):
        # Time-weight the latest matched frame, capped by its freshness limit.
        # An empty/invalid next frame stops coverage immediately.
        if now < self.last_accounted:
            raise ValueError('monotonic clock moved backwards')
        self.observed_time += max(
            0.0, min(now, self.valid_until) - self.last_accounted)
        self.last_accounted = now

    def observe(self, now, source_age, distances):
        self.advance(now)
        distances = [d for d in distances if math.isfinite(d) and d >= 0.0]
        valid = bool(distances) and 0.0 <= source_age <= self.max_age
        self.valid_until = now + self.max_age - source_age if valid else now
        if valid:
            nearest = min(distances)
            self.minimum = nearest if self.minimum is None else min(self.minimum, nearest)
            self.samples += 1

    def finish(self, now, outcome, reason=''):
        self.advance(now)
        elapsed = now - self.start_mono
        success = outcome == 'reached'
        interrupted = outcome in ('recorder_stopped', 'superseded')
        self.row.update(
            outcome=outcome, interrupted=interrupted, success=success, elapsed_s=elapsed,
            time_to_goal_s=elapsed if success else '',
            min_observed_center_distance_m=(
                self.minimum if self.minimum is not None else ''),
            observed_time_s=self.observed_time,
            observed_fraction=self.observed_time / elapsed if elapsed > 0 else 0.0,
            distance_samples=self.samples, reason=reason)
        return self.row.copy()
