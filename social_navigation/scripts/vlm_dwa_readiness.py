#!/usr/bin/env python3
"""Gate VLM-DWA startup on fresh ROS data and transforms."""

import sys
import time
from typing import Dict, Optional

import rclpy
from builtin_interfaces.msg import Time as TimeMsg
from lifecycle_msgs.msg import State
from lifecycle_msgs.srv import GetState
from nav_msgs.msg import Odometry
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import LaserScan
from tf2_ros import Buffer, TransformListener


NANOSECONDS_PER_SECOND = 1_000_000_000


def stamp_to_ns(stamp: TimeMsg) -> int:
    return stamp.sec * NANOSECONDS_PER_SECOND + stamp.nanosec


class VlmDwaReadiness(Node):
    """Exit only after the TF chain required by the next launch stage is fresh."""

    def __init__(self) -> None:
        super().__init__('vlm_dwa_readiness')
        self.declare_parameter('mode', 'sim')
        self.declare_parameter('timeout_s', 45.0)
        self.declare_parameter('max_age_s', 2.0)
        self.declare_parameter('required_samples', 3)
        self.declare_parameter('sample_period_s', 0.2)

        self.mode = str(self.get_parameter('mode').value)
        self.timeout_s = float(self.get_parameter('timeout_s').value)
        self.max_age_ns = int(
            float(self.get_parameter('max_age_s').value) * NANOSECONDS_PER_SECOND)
        self.required_samples = int(self.get_parameter('required_samples').value)
        sample_period_s = float(self.get_parameter('sample_period_s').value)
        if self.mode not in ('sim', 'localization'):
            raise ValueError("mode must be 'sim' or 'localization'")

        self.latest_clock_ns: Optional[int] = None
        self.latest_scan_ns: Optional[int] = None
        self.latest_odom_ns: Optional[int] = None
        self.good_samples = 0
        self.last_good_sample_ns: Optional[int] = None
        self.start_monotonic = time.monotonic()
        self.exit_code = 1
        self.finished = False
        self.lifecycle_states: Dict[str, Optional[int]] = {
            'amcl': None,
            'map_server': None,
        }
        self.lifecycle_futures = {}

        self.create_subscription(Clock, '/clock', self.clock_callback, qos_profile_sensor_data)
        self.create_subscription(LaserScan, '/scan', self.scan_callback, qos_profile_sensor_data)
        self.create_subscription(Odometry, '/odom', self.odom_callback, qos_profile_sensor_data)
        self.tf_buffer = Buffer(cache_time=Duration(seconds=10.0), node=self)
        self.tf_listener = TransformListener(self.tf_buffer, self, spin_thread=False)
        self.lifecycle_clients = {
            name: self.create_client(GetState, f'/{name}/get_state')
            for name in self.lifecycle_states
        }
        self.timer = self.create_timer(sample_period_s, self.evaluate)

        target = 'odom -> base_link' if self.mode == 'sim' else 'map -> odom'
        self.get_logger().info(
            f'Waiting for fresh {target} data ({self.required_samples} samples, '
            f'timeout={self.timeout_s:.1f}s).')

    def clock_callback(self, message: Clock) -> None:
        self.latest_clock_ns = stamp_to_ns(message.clock)

    def scan_callback(self, message: LaserScan) -> None:
        self.latest_scan_ns = stamp_to_ns(message.header.stamp)

    def odom_callback(self, message: Odometry) -> None:
        self.latest_odom_ns = stamp_to_ns(message.header.stamp)

    def is_fresh(self, stamp_ns: Optional[int]) -> bool:
        if stamp_ns is None:
            return False
        if self.mode == 'sim':
            reference_ns = self.latest_clock_ns
        else:
            # Real robots do not publish /clock; compare sensor/TF stamps with
            # this node's system clock instead.
            reference_ns = self.get_clock().now().nanoseconds
        if reference_ns is None:
            return False
        # AMCL can intentionally future-date its transform by transform_tolerance.
        return abs(reference_ns - stamp_ns) <= self.max_age_ns

    def poll_lifecycle_states(self) -> None:
        for name, client in self.lifecycle_clients.items():
            future = self.lifecycle_futures.get(name)
            if future is not None and not future.done():
                continue
            if not client.service_is_ready():
                continue
            future = client.call_async(GetState.Request())
            self.lifecycle_futures[name] = future
            future.add_done_callback(
                lambda result, node_name=name: self.store_state(node_name, result))

    def store_state(self, name: str, future) -> None:
        try:
            self.lifecycle_states[name] = future.result().current_state.id
        except Exception as error:  # Service can disappear during lifecycle startup.
            self.get_logger().debug(f'Cannot read {name} lifecycle state: {error}')

    def lifecycle_is_active(self) -> bool:
        self.poll_lifecycle_states()
        return all(state == State.PRIMARY_STATE_ACTIVE for state in self.lifecycle_states.values())

    def current_transform_stamp_ns(self) -> Optional[int]:
        source = 'base_link' if self.mode == 'sim' else 'odom'
        target = 'odom' if self.mode == 'sim' else 'map'
        try:
            transform = self.tf_buffer.lookup_transform(target, source, Time())
        except Exception:
            return None
        return stamp_to_ns(transform.header.stamp)

    def evaluate(self) -> None:
        if self.finished:
            return
        if time.monotonic() - self.start_monotonic > self.timeout_s:
            self.finish(False, 'Timed out waiting for fresh localization data.')
            return

        transform_ns = self.current_transform_stamp_ns()
        ready = self.is_fresh(transform_ns)
        if self.mode == 'sim':
            ready = ready and self.is_fresh(self.latest_scan_ns) and self.is_fresh(self.latest_odom_ns)
        else:
            ready = ready and self.lifecycle_is_active()

        # Simulation samples must advance with /clock. Real robots use the
        # node's system clock because they do not need a /clock publisher.
        sample_ns = (self.latest_clock_ns if self.mode == 'sim'
                     else self.get_clock().now().nanoseconds)
        if ready and sample_ns != self.last_good_sample_ns:
            self.good_samples += 1
            self.last_good_sample_ns = sample_ns
        elif not ready:
            self.good_samples = 0
            self.last_good_sample_ns = None

        if self.good_samples >= self.required_samples:
            self.finish(True, 'Readiness checks passed.')

    def finish(self, success: bool, message: str) -> None:
        self.finished = True
        self.exit_code = 0 if success else 1
        log = self.get_logger().info if success else self.get_logger().error
        log(message)
        self.timer.cancel()


def main() -> int:
    rclpy.init()
    node = VlmDwaReadiness()
    try:
        while rclpy.ok() and not node.finished:
            rclpy.spin_once(node, timeout_sec=0.1)
    except KeyboardInterrupt:
        pass
    finally:
        if rclpy.ok():
            rclpy.shutdown()
        node.destroy_node()
    return node.exit_code


if __name__ == '__main__':
    sys.exit(main())
