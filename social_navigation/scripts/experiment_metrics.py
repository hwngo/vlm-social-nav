#!/usr/bin/env python3
"""Read-only RL/DWB experiment recorder. See EXPERIMENT_METRICS.md."""

import argparse
import csv
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import time

import rclpy
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.time import Time
from rclpy.utilities import remove_ros_args
from geometry_msgs.msg import PoseStamped
from rcl_interfaces.msg import Log
from social_perception.msg import People, PeopleObservations
from std_msgs.msg import String
from tf2_ros import Buffer, TransformException, TransformListener

from experiment_metrics_core import SUMMARY_FIELDS, Trial


RESULT_TOPIC = '/experiment_metrics/result'


def stamp_seconds(stamp):
    return float(stamp.sec) + float(stamp.nanosec) * 1e-9


def stamp_key(stamp):
    return stamp.sec * 1_000_000_000 + stamp.nanosec


def csv_writer(path, fields):
    handle = path.open('x', newline='', encoding='utf-8')
    writer = csv.DictWriter(handle, fieldnames=fields)
    writer.writeheader()
    handle.flush()
    return handle, writer


class ExperimentMetrics(Node):
    """Observe goals/logs and timestamp-matched visible people without motion output."""

    def __init__(self, args):
        super().__init__('experiment_metrics')
        self.args = args
        self.trial = None
        self.counter = 0
        self.recorded = 0
        self.evaluated = 0
        self.interrupted = 0
        self.successes = 0
        self.people_cache = {}
        self.observation_cache = {}
        self.pending = {}
        self.last_goal_key = None
        self.last_frame_key = -1
        self.bag = None
        self.bag_log = None
        self.closed = False
        self.handles = []
        self.goal_topic = args.goal_topic or (
            '/rl_goal_pose' if args.pipeline == 'rl' else '/vlm_dwa/goal_pose')
        session = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
        self.directory = Path(args.output_dir).expanduser() / (
            f'{session}_{args.pipeline}_{args.scenario}')
        self.directory.mkdir(parents=True, exist_ok=False)
        for name, fields in (
            ('summary', SUMMARY_FIELDS),
            ('samples', ('trial_id', 'elapsed_s', 'source_ros_s', 'source_age_s',
                         'detected_count', 'matched_count', 'valid_count',
                         'nearest_id', 'min_center_distance_m', 'status')),
            ('events', ('trial_id', 'ros_s', 'elapsed_s', 'event', 'note')),
        ):
            handle, writer = csv_writer(self.directory / f'{name}.csv', fields)
            self.handles.append(handle)
            setattr(self, f'{name}_writer', writer)
        self.buffer = Buffer(cache_time=Duration(seconds=15.0))
        self.listener = TransformListener(self.buffer, self)
        self.result_pub = self.create_publisher(String, RESULT_TOPIC, 10)
        self.create_subscription(PoseStamped, self.goal_topic, self.on_goal, 10)
        self.create_subscription(People, args.people_topic, self.on_people, 10)
        self.create_subscription(
            PeopleObservations, args.observations_topic, self.on_observations, 10)
        # Both deployed controllers already emit these completion/failure logs.
        # This avoids changing either controller or mistaking a canceled detour
        # action for the end of the overall DWB navigation task.
        self.create_subscription(Log, '/rosout', self.on_log, 100)
        self.create_timer(0.1, self.tick)
        metadata = vars(args).copy()
        metadata.update(
            goal_topic=self.goal_topic,
            distance_definition='planar person-center to base-frame origin, metres',
            coverage_definition=(
                'time-weighted latest valid matched detection, until next frame '
                'or max_age; not full-trajectory human visibility'),
            completion_source=('social_rl_agent: goal reached' if args.pipeline == 'rl'
                               else 'vlm_dwa_replanner: Nav2 task completed.'),
            success_definition='controller reported arrival; no automatic collision detection',
            interrupted_definition='recorder stopped during trial or goal superseded',
            external_video='record separately and identify by session/trial_id')
        (self.directory / 'metadata.json').write_text(
            json.dumps(metadata, indent=2), encoding='utf-8')
        if not args.no_bag:
            self.start_bag()
        self.get_logger().info(
            f'READY {args.pipeline}: goal={self.goal_topic}; files={self.directory}')

    def flush(self):
        for handle in self.handles:
            handle.flush()

    def event(self, name, note=''):
        self.events_writer.writerow(dict(
            trial_id=self.trial.row['trial_id'] if self.trial else '',
            ros_s=self.get_clock().now().nanoseconds * 1e-9,
            elapsed_s=time.monotonic() - self.trial.start_mono if self.trial else '',
            event=name, note=note))
        self.flush()

    def start_bag(self):
        topics = list(dict.fromkeys([
            self.goal_topic, self.args.people_topic, self.args.observations_topic,
            '/tf', '/tf_static', '/odom', '/cmd_vel', '/cmd_vel_nav', '/scan',
            '/map', '/plan',
            '/rosout', '/social_perception/vlm_person_states',
            '/social_rl/constraint_field', RESULT_TOPIC,
        ] + ([self.args.rgb_topic] if self.args.record_rgb else [])))
        self.bag_log = (self.directory / 'rosbag.log').open('x', encoding='utf-8')
        try:
            self.bag = subprocess.Popen(
                ['ros2', 'bag', 'record', '--storage', 'sqlite3', '--output',
                 str(self.directory / 'rosbag')] + topics,
                stdout=self.bag_log, stderr=subprocess.STDOUT, start_new_session=True)
        except OSError as error:
            self.event('bag_error', str(error))
            self.get_logger().error(f'Rosbag could not start: {error}')

    def on_goal(self, msg):
        key = (stamp_key(msg.header.stamp), msg.header.frame_id,
               msg.pose.position.x, msg.pose.position.y)
        if key == self.last_goal_key:
            return
        if not msg.header.frame_id or not all(math.isfinite(v) for v in key[2:]):
            self.get_logger().error('Ignoring goal with missing frame or invalid position')
            return
        self.last_goal_key = key
        if self.trial:
            self.finish('superseded', 'new goal received before trial ended')
        self.counter += 1
        self.trial = Trial(
            self.counter, self.args.pipeline, self.args.scenario,
            self.get_clock().now().nanoseconds * 1e-9, time.monotonic(),
            msg.header.frame_id, msg.pose.position.x, msg.pose.position.y,
            self.args.max_age)
        self.people_cache.clear()
        self.observation_cache.clear()
        self.pending.clear()
        self.last_frame_key = -1
        self.event('start', f'goal=({key[2]}, {key[3]}) in {key[1]}')
        self.get_logger().info(f'START trial={self.counter}; timeout={self.args.timeout}s')

    def on_people(self, msg):
        if self.trial:
            key = stamp_key(msg.header.stamp)
            self.people_cache[key] = msg
            self.queue_frame(key)

    def on_observations(self, msg):
        if self.trial:
            key = stamp_key(msg.header.stamp)
            self.observation_cache[key] = msg
            self.queue_frame(key)

    def queue_frame(self, key):
        if key in self.people_cache and key in self.observation_cache:
            self.pending[key] = (self.people_cache.pop(key),
                                 self.observation_cache.pop(key))
        for cache in (self.people_cache, self.observation_cache, self.pending):
            while len(cache) > 100:
                del cache[min(cache)]

    def measure_frame(self, key, people, observations):
        source = stamp_seconds(people.header.stamp)
        age = self.get_clock().now().nanoseconds * 1e-9 - source
        visible = {p.id for p in observations.people}
        matched = [p for p in people.people if p.id in visible]
        distances = []
        status = 'ok'
        if source < self.trial.row['start_ros_s']:
            return
        if age < 0.0 or age > self.args.max_age:
            status = 'stale_or_future_frame'
        elif not matched:
            status = 'no_visible_3d_person' if visible else 'no_detection'
        else:
            try:
                # Use the camera timestamp, not latest TF. Both coordinates
                # describe the same instant even while the robot is moving.
                transform = self.buffer.lookup_transform(
                    self.args.base_frame, people.header.frame_id,
                    Time.from_msg(people.header.stamp)).transform
            except TransformException:
                # TF can arrive after the image; retry until max_age expires.
                return False
            q = transform.rotation
            rotation = (
                (1 - 2*(q.y*q.y + q.z*q.z), 2*(q.x*q.y - q.z*q.w),
                 2*(q.x*q.z + q.y*q.w)),
                (2*(q.x*q.y + q.z*q.w), 1 - 2*(q.x*q.x + q.z*q.z),
                 2*(q.y*q.z - q.x*q.w)))
            t = transform.translation
            for person in matched:
                p = person.pose.position
                xyz = (p.x, p.y, p.z)
                x = t.x + sum(a*b for a, b in zip(rotation[0], xyz))
                y = t.y + sum(a*b for a, b in zip(rotation[1], xyz))
                distance = math.hypot(x, y)
                if math.isfinite(distance):
                    distances.append((distance, person.id))
            if not distances:
                status = 'invalid_positions'
        now = time.monotonic()
        self.trial.observe(now, age, [d for d, _ in distances])
        nearest, nearest_id = min(distances) if distances else ('', '')
        self.samples_writer.writerow(dict(
            trial_id=self.trial.row['trial_id'], elapsed_s=now-self.trial.start_mono,
            source_ros_s=source, source_age_s=age, detected_count=len(visible),
            matched_count=len(matched), valid_count=len(distances),
            nearest_id=nearest_id, min_center_distance_m=nearest, status=status))
        self.flush()
        return True

    def on_log(self, msg):
        if not self.trial or stamp_seconds(msg.stamp) < self.trial.row['start_ros_s']:
            return
        expected = ('social_rl_agent' if self.args.pipeline == 'rl'
                    else 'vlm_dwa_replanner')
        if msg.name != expected and not msg.name.endswith('.' + expected):
            return
        if ((self.args.pipeline == 'rl' and msg.msg == 'goal reached') or
                (self.args.pipeline == 'dwb' and msg.msg == 'Nav2 task completed.')):
            self.finish('reached', msg.msg)
        elif self.args.pipeline == 'dwb' and msg.level >= Log.ERROR:
            # Warnings about missing people/TF are not terminal task failures.
            self.finish('controller_failure', msg.msg)

    def tick(self):
        if self.bag and self.bag.poll() is not None:
            code = self.bag.returncode
            self.bag = None
            self.event('bag_error', f'exit code {code}; inspect rosbag.log')
            self.get_logger().error('ROSBAG STOPPED; inspect rosbag.log; CSV recording continues')
        if not self.trial:
            return
        for key in sorted(list(self.pending)):
            people, observations = self.pending[key]
            if key <= self.last_frame_key:
                del self.pending[key]
                continue
            if self.measure_frame(key, people, observations) is False:
                break
            self.last_frame_key = key
            del self.pending[key]
        now = time.monotonic()
        self.trial.advance(now)
        if now - self.trial.start_mono >= self.args.timeout:
            self.finish('timeout', 'measurement timeout; controller is NOT stopped')

    def finish(self, outcome, reason):
        row = self.trial.finish(time.monotonic(), outcome, reason)
        # Append each trial once; interrupted rows stay available for auditing.
        self.summary_writer.writerow(row)
        self.recorded += 1
        self.interrupted += int(row['interrupted'])
        self.evaluated += int(not row['interrupted'])
        self.successes += int(row['success'])
        self.save_totals()
        self.event('end', json.dumps(row))
        self.result_pub.publish(String(data=json.dumps(row)))
        distance = row['min_observed_center_distance_m']
        distance = f'{distance:.3f}m' if distance != '' else 'N/A'
        self.get_logger().info(
            f'END trial={row["trial_id"]} {outcome}; elapsed={row["elapsed_s"]:.2f}s; '
            f'min_observed={distance}; coverage={row["observed_fraction"]:.1%}; '
            f'interrupted={row["interrupted"]}; '
            f'success={self.successes}/{self.evaluated} evaluated')
        if row['distance_samples'] == 0:
            self.get_logger().warn('NO VALID HUMAN DISTANCE; this is missing data, not safe clearance')
        self.trial = None
        self.flush()

    def save_totals(self):
        totals = dict(
            trials=self.recorded, interrupted_trials=self.interrupted,
            evaluated_trials=self.evaluated, successes=self.successes,
            success_rate=self.successes / self.evaluated if self.evaluated else None)
        (self.directory / 'totals.json').write_text(
            json.dumps(totals, indent=2), encoding='utf-8')

    def close(self):
        if self.closed:
            return
        self.closed = True
        if self.trial:
            self.finish('recorder_stopped', 'recorder exited during trial')
        if self.bag and self.bag.poll() is None:
            os.killpg(self.bag.pid, signal.SIGINT)
            try:
                self.bag.wait(timeout=10.0)
            except subprocess.TimeoutExpired:
                self.get_logger().error('Rosbag is still finalizing; check its process before exiting')
        if self.bag_log:
            self.bag_log.close()
        for handle in self.handles:
            handle.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pipeline', choices=('rl', 'dwb'), required=True)
    parser.add_argument('--scenario', default='walking',
                        help='session label; letters/digits/underscore/hyphen only')
    parser.add_argument('--output-dir', default='~/social_experiments')
    parser.add_argument('--timeout', type=float, default=120.0, help='trial timeout, seconds > 0')
    parser.add_argument('--max-age', type=float, default=0.5,
                        help='maximum detection age / coverage hold, seconds > 0')
    parser.add_argument('--base-frame', default='base_footprint')
    parser.add_argument('--goal-topic', default='')
    parser.add_argument('--people-topic', default='/people/tracks')
    parser.add_argument('--observations-topic', default='/people_observations')
    parser.add_argument('--no-bag', action='store_true', help='CSV only; rosbag is on by default')
    parser.add_argument('--record-rgb', action='store_true', help='also bag RGB; increases disk usage')
    parser.add_argument('--rgb-topic', default='/camera/color/image_raw')
    args = parser.parse_args(remove_ros_args()[1:])
    if (not math.isfinite(args.timeout) or args.timeout <= 0 or
            not math.isfinite(args.max_age) or args.max_age <= 0):
        parser.error('--timeout and --max-age must be finite and > 0')
    if not args.scenario or any(not (c.isalnum() or c in '_-') for c in args.scenario):
        parser.error('invalid --scenario label')
    # Keep the context alive while saving interrupted trials and flushing bags.
    rclpy.init(signal_handler_options=rclpy.signals.SignalHandlerOptions.NO)
    node = None
    try:
        node = ExperimentMetrics(args)
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node:
            node.close()
            node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
