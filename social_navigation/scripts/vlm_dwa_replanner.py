#!/usr/bin/env python3
"""Turn one VLM side decision into one Nav2 waypoint navigation task."""

import math
import time
from typing import Callable, Optional, Sequence, Tuple

import rclpy
from action_msgs.msg import GoalStatus
from geometry_msgs.msg import PointStamped, PoseStamped
from nav2_msgs.action import NavigateThroughPoses, NavigateToPose
from rclpy.action import ActionClient
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.time import Time
from tf2_geometry_msgs import do_transform_point
from tf2_ros import Buffer, TransformException, TransformListener

from social_perception.msg import People, VlmPersonStates
from vlm_dwa_geometry import parse_direction, side_waypoints


class VlmDwaReplanner(Node):
    """Own the baseline goal and replace it once with a fixed map-frame detour."""

    def __init__(self) -> None:
        super().__init__('vlm_dwa_replanner')
        self.declare_parameter('goal_topic', '/vlm_dwa/goal_pose')
        self.declare_parameter('people_topic', '/people/tracks')
        self.declare_parameter('vlm_topic', '/social_perception/vlm_person_states')
        self.declare_parameter('global_frame', 'map')
        self.declare_parameter('base_frame', 'base_footprint')
        # Metres; offsets create a 1.3 m lateral and 0.5 m longitudinal detour.
        self.declare_parameter('lateral_offset_m', 1.3)
        self.declare_parameter('longitudinal_offset_m', 0.5)
        # Seconds; prevents an occluded/coasted track becoming a new waypoint.
        self.declare_parameter('max_people_age_s', 1.0)
        self.declare_parameter('navigate_to_pose_bt', '')
        self.declare_parameter('navigate_through_poses_bt', '')

        self.global_frame = str(self.get_parameter('global_frame').value)
        self.base_frame = str(self.get_parameter('base_frame').value)
        self.lateral_offset_m = float(self.get_parameter('lateral_offset_m').value)
        self.longitudinal_offset_m = float(
            self.get_parameter('longitudinal_offset_m').value)
        self.max_people_age_s = float(self.get_parameter('max_people_age_s').value)
        self.navigate_to_pose_bt = str(self.get_parameter('navigate_to_pose_bt').value)
        self.navigate_through_poses_bt = str(
            self.get_parameter('navigate_through_poses_bt').value)
        if self.lateral_offset_m <= 0.0 or self.longitudinal_offset_m <= 0.0:
            raise ValueError('lateral_offset_m and longitudinal_offset_m must be positive')

        self.latest_people: Optional[People] = None
        self.final_goal: Optional[PoseStamped] = None
        self.active_handle = None
        self.active_mode = ''
        self.task_id = 0
        self.task_active = False
        self.task_started_at: Optional[float] = None
        self.pending_direction: Optional[str] = None
        self.vlm_replanned = False
        self.replan_in_progress = False

        self.tf_buffer = Buffer(cache_time=Duration(seconds=10.0), node=self)
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.navigate_to_pose = ActionClient(self, NavigateToPose, 'navigate_to_pose')
        self.navigate_through_poses = ActionClient(
            self, NavigateThroughPoses, 'navigate_through_poses')

        self.create_subscription(
            PoseStamped, str(self.get_parameter('goal_topic').value),
            self.goal_callback, 10)
        self.create_subscription(
            People, str(self.get_parameter('people_topic').value),
            self.people_callback, 10)
        self.create_subscription(
            VlmPersonStates, str(self.get_parameter('vlm_topic').value),
            self.vlm_callback, 10)
        self.get_logger().info(
            'VLM-DWA replanner ready: RViz goal -> NavigateToPose -> one VLM-side detour.')

    def goal_callback(self, goal: PoseStamped) -> None:
        """Start a new task; RViz must publish goals in the map frame."""
        if goal.header.frame_id != self.global_frame:
            self.get_logger().error(
                f'Ignoring goal in {goal.header.frame_id!r}; expected {self.global_frame!r}.')
            return
        self.task_id += 1
        task_id = self.task_id
        self.task_started_at = time.monotonic()
        self.final_goal = goal
        self.task_active = True
        self.pending_direction = None
        self.vlm_replanned = False
        self.replan_in_progress = False
        self.get_logger().info('New VLM-DWA task: requesting the normal NavFn path.')
        self.cancel_active_then(task_id, lambda: self.send_initial_goal(task_id))

    def people_callback(self, message: People) -> None:
        self.latest_people = message

    def vlm_callback(self, message: VlmPersonStates) -> None:
        direction = parse_direction(message.raw_response)
        if (not self.task_active or self.vlm_replanned or
                self.replan_in_progress or direction is None):
            return
        if self.pending_direction is None:
            self.pending_direction = direction
        self.try_apply_pending_direction()

    def try_apply_pending_direction(self) -> None:
        if (not self.task_active or self.active_handle is None or
                self.active_mode != 'initial' or self.vlm_replanned or
                self.replan_in_progress or self.pending_direction is None):
            return
        direction = self.pending_direction
        selected = self.outermost_person_in_base(direction)
        if selected is None:
            self.get_logger().warn(
                f'VLM said {direction} but no fresh transformable person is available.')
            return
        waypoints = self.map_waypoints(*selected, direction)
        if waypoints is None:
            return
        self.pending_direction = None
        task_id = self.task_id
        self.replan_in_progress = True
        self.active_mode = 'transition'
        self.get_logger().info(
            f'VLM {direction}: canceling the normal goal for one fixed waypoint detour.')
        self.cancel_active_then(
            task_id, lambda: self.send_through_poses(task_id, waypoints))

    def outermost_person_in_base(
        self, direction: str,
    ) -> Optional[Tuple[float, float]]:
        """Transform latest tracked people and choose the person on that side."""
        people = self.latest_people
        if people is None or not people.header.frame_id or not people.people:
            return None
        now = self.get_clock().now()
        stamp = Time.from_msg(people.header.stamp)
        if abs((now - stamp).nanoseconds) > int(self.max_people_age_s * 1e9):
            self.get_logger().warn('Latest people message is too old for a VLM detour.')
            return None
        try:
            transform = self.tf_buffer.lookup_transform(
                self.base_frame, people.header.frame_id, Time())
        except TransformException as error:
            self.get_logger().warn(f'Cannot transform people to {self.base_frame}: {error}')
            return None

        positions = []
        for person in people.people:
            point = PointStamped()
            point.header.frame_id = people.header.frame_id
            point.header.stamp = now.to_msg()
            point.point = person.pose.position
            try:
                local = do_transform_point(point, transform)
            except Exception as error:
                self.get_logger().warn(f'Cannot transform person {person.id}: {error}')
                continue
            if math.isfinite(local.point.x) and math.isfinite(local.point.y):
                positions.append((local.point.x, local.point.y))
        selector = min if direction == 'right' else max
        return selector(positions, key=lambda position: position[1], default=None)

    def map_waypoints(
        self, person_x: float, person_y: float, direction: str,
    ) -> Optional[Sequence[PoseStamped]]:
        """Freeze base-frame geometry in map immediately, before the robot moves."""
        try:
            transform = self.tf_buffer.lookup_transform(
                self.global_frame, self.base_frame, Time())
        except TransformException as error:
            self.get_logger().warn(f'Cannot transform waypoints to {self.global_frame}: {error}')
            return None

        map_poses = []
        for x, y in side_waypoints(
                person_x, person_y, self.lateral_offset_m,
                self.longitudinal_offset_m, direction):
            point = PointStamped()
            point.header.frame_id = self.base_frame
            point.header.stamp = self.get_clock().now().to_msg()
            point.point.x = x
            point.point.y = y
            point.point.z = 0.0
            map_point = do_transform_point(point, transform)
            pose = PoseStamped()
            pose.header = map_point.header
            pose.pose.position = map_point.point
            # NavFn plans from positions. The neutral quaternion does not
            # impose an intermediate heading; final goal keeps user yaw.
            pose.pose.orientation.w = 1.0
            map_poses.append(pose)
        return map_poses

    def cancel_active_then(self, task_id: int, after_cancel: Callable[[], None]) -> None:
        """Wait for the cancelled Nav2 action to finish before replacing it."""
        handle = self.active_handle
        self.active_handle = None
        if handle is None:
            after_cancel()
            return

        future = handle.cancel_goal_async()

        def cancelled(cancel_future) -> None:
            if task_id != self.task_id or not self.task_active:
                return
            try:
                response = cancel_future.result()
            except Exception as error:
                self.stop_task(f'Could not cancel previous Nav2 task: {error}')
                return

            if not response.goals_canceling:
                self.stop_task('Nav2 rejected cancellation of the previous task.')
                return

            # Cancel acknowledgement is not enough: wait until bt_navigator
            # has fully released the old action and returns CANCELED.
            result_future = handle.get_result_async()

            def cancelled_result(result_response) -> None:
                if task_id != self.task_id or not self.task_active:
                    return
                try:
                    status = result_response.result().status
                except Exception as error:
                    self.stop_task(
                        f'Could not obtain cancelled Nav2 task result: {error}')
                    return

                if status != GoalStatus.STATUS_CANCELED:
                    self.stop_task(
                        f'Cancelled Nav2 task ended with status {status}; task stopped.')
                    return

                after_cancel()

            result_future.add_done_callback(cancelled_result)

        future.add_done_callback(cancelled)

    def send_initial_goal(self, task_id: int) -> None:
        if task_id != self.task_id or not self.task_active or self.final_goal is None:
            return
        if not self.navigate_to_pose.wait_for_server(timeout_sec=2.0):
            self.stop_task('NavigateToPose action server is unavailable.')
            return
        goal = NavigateToPose.Goal()
        goal.pose = self.final_goal
        goal.behavior_tree = self.navigate_to_pose_bt
        self.active_mode = 'initial'
        future = self.navigate_to_pose.send_goal_async(goal)
        future.add_done_callback(
            lambda response, value=task_id: self.goal_response(response, value, 'initial'))

    def send_through_poses(
        self, task_id: int, waypoints: Sequence[PoseStamped],
    ) -> None:
        if task_id != self.task_id or not self.task_active or self.final_goal is None:
            return
        if not self.navigate_through_poses.wait_for_server(timeout_sec=2.0):
            self.stop_task('NavigateThroughPoses action server is unavailable.')
            return
        goal = NavigateThroughPoses.Goal()
        goal.poses = list(waypoints) + [self.final_goal]
        goal.behavior_tree = self.navigate_through_poses_bt
        self.active_mode = 'through_poses'
        future = self.navigate_through_poses.send_goal_async(goal)
        future.add_done_callback(
            lambda response, value=task_id: self.goal_response(response, value, 'through_poses'))

    def goal_response(self, response_future, task_id: int, mode: str) -> None:
        if task_id != self.task_id or not self.task_active or self.active_mode != mode:
            return
        try:
            handle = response_future.result()
        except Exception as error:
            self.stop_task(f'Nav2 did not accept {mode}: {error}')
            return
        if not handle.accepted:
            self.stop_task(f'Nav2 rejected {mode}; task stopped.')
            return
        self.active_handle = handle
        if mode == 'initial':
            self.try_apply_pending_direction()
        elif mode == 'through_poses':
            self.vlm_replanned = True
            self.replan_in_progress = False
            self.get_logger().info('Fixed map-frame waypoint task accepted; later VLM results are ignored.')
        result_future = handle.get_result_async()
        result_future.add_done_callback(
            lambda result, value=task_id, action_mode=mode:
            self.navigation_result(result, value, action_mode))

    def navigation_result(self, result_future, task_id: int, mode: str) -> None:
        if task_id != self.task_id or not self.task_active or self.active_mode != mode:
            return
        try:
            status = result_future.result().status
        except Exception as error:
            self.stop_task(f'Nav2 task ended with an exception: {error}')
            return
        if status == GoalStatus.STATUS_SUCCEEDED:
            elapsed = time.monotonic() - self.task_started_at
            self.stop_task('Nav2 task completed.')
            self.get_logger().info(f'goal time: {elapsed:.2f} s')
        elif status != GoalStatus.STATUS_CANCELED:
            self.stop_task(f'Nav2 task failed with status {status}; task stopped.')

    def stop_task(self, reason: str) -> None:
        self.get_logger().error(reason)
        self.task_active = False
        self.task_started_at = None
        self.active_handle = None
        self.active_mode = ''
        self.pending_direction = None
        self.replan_in_progress = False

def main(args=None) -> None:
    rclpy.init(args=args)
    node = VlmDwaReplanner()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
