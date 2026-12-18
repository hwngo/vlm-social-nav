"""Continuously ground tracker + VLM output into the deploy ConstraintField."""

from dataclasses import replace
import math
import os

from builtin_interfaces.msg import Time as TimeMsg
import rclpy
from rclpy.node import Node
from social_perception.msg import PeopleObservations
from std_msgs.msg import String
from tf2_ros import Buffer, TransformListener
from visualization_msgs.msg import MarkerArray
import yaml

from social_rl.constraint_field import (ConstraintField, Zone, ZoneSample,
                                        _waiting_sigmas, compile_zones)
from social_rl.field_markers import FieldMarkerRenderer
from social_rl.field_transport import field_to_json
from social_rl.ground_truth import GroundTruthPeople
from social_rl.observation import ObservationConfig
from social_rl.ros_interface import (EnvConfig, PerceptionBridge,
                                     inverse_transform_point,
                                     quaternion_to_yaw, rotate_vector,
                                     transform_point)


ZONE_RETENTION_SECONDS = 1.0
WALKING_RETENTION_SECONDS = 5.0
WALKING_CAMERA_TIMEOUT_SECONDS = 0.6


def _config_path(model_path: str, configured_path: str) -> str:
    path = os.path.expanduser(configured_path)
    if path:
        return path
    path = os.path.join(os.path.dirname(model_path), 'env_config.yaml')
    if os.path.exists(path):
        return path
    return os.path.join(
        os.path.dirname(os.path.dirname(model_path)), 'env_config.yaml')


def _wrap_angle(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


def _transform_field(field, transform, target_frame: str, *, inverse: bool):
    """Move zone geometry between the robot and fixed odometry frames."""
    yaw = quaternion_to_yaw(transform.rotation)
    angle_delta = -yaw if inverse else yaw
    zones = []
    for zone in field.zones:
        samples = []
        for sample in zone.trajectory_of_zone:
            center = (inverse_transform_point(transform, *sample.center)
                      if inverse else
                      transform_point(transform, *sample.center))
            samples.append(replace(
                sample,
                center=center,
                orientation=_wrap_angle(sample.orientation + angle_delta)))
        zones.append(replace(zone, trajectory_of_zone=tuple(samples)))
    return replace(field, frame=target_frame, zones=tuple(zones))


class LockedTalkingField:
    """Keep a talking zone fixed after either member leaves the camera."""

    def __init__(self, goal_frame: str, robot_frame: str,
                 retention_seconds: float = ZONE_RETENTION_SECONDS):
        self._goal_frame = goal_frame
        self._robot_frame = robot_frame
        self._retention_seconds = retention_seconds
        self._locked = None
        self._last_observed_at = None

    @property
    def locked(self) -> bool:
        return self._locked is not None

    @property
    def scene_type(self) -> str:
        return self._locked.zones[0].scene_type if self.locked else ''

    def try_lock(self, field, goal_to_robot, now: float,
                 observed_at=None) -> bool:
        """Store the first hard talking or soft waiting zone in the fixed goal frame."""
        if self.locked:
            return False
        locked_zone = next((
            zone for zone in field.zones
            if (zone.scene_type == 'talking' and zone.hardness == 'hard')
            or (zone.scene_type == 'waiting' and zone.hardness == 'soft')), None)
        if locked_zone is None:
            return False
        if observed_at is not None:
            # Memory can still contain a track after its hold expires. Require
            # IDs to have been seen recently before accepting it again.
            if any(str(track_id) not in observed_at
                   for track_id in locked_zone.track_ids):
                return False
            age = now - self._pair_last_seen(locked_zone, observed_at, now)
            if not -0.25 <= age < self._retention_seconds:
                return False
        locked_field = replace(field, zones=(locked_zone,))
        self._locked = _transform_field(
            locked_field, goal_to_robot, self._goal_frame, inverse=True)
        self._last_observed_at = self._pair_last_seen(
            locked_zone, observed_at, now)
        return True

    @staticmethod
    def _pair_last_seen(zone, observed_at, now):
        # The pair stops being fully visible when its first member disappears.
        if observed_at is None:
            return float(now)
        stamps = [observed_at.get(str(track_id), now)
                  for track_id in zone.track_ids]
        return min(float(now), *(float(stamp) for stamp in stamps))

    def note_observations(self, observed_at, now: float) -> None:
        """Extend the hold only while both original track IDs reach the camera."""
        if (self.locked and all(str(track_id) in observed_at
                                for track_id in self._locked.zones[0].track_ids)):
            last_seen = self._pair_last_seen(
                self._locked.zones[0], observed_at, now)
            self._last_observed_at = max(self._last_observed_at, last_seen)

    def expire_if_due(self, now: float) -> bool:
        """Clear the zone after the configured camera-loss interval."""
        if not self.locked:
            return False
        elapsed = float(now) - self._last_observed_at
        if 0.0 <= elapsed < self._retention_seconds:
            return False
        self._locked = None
        self._last_observed_at = None
        return True

    def for_robot(self, goal_to_robot):
        """Express the fixed world zone in the moving robot frame for RL."""
        if not self.locked:
            raise RuntimeError('no talking constraint has been locked yet')
        return _transform_field(
            self._locked, goal_to_robot, self._robot_frame, inverse=False)

    def for_visualization(self):
        """Return the same locked zone in its stable odometry frame."""
        if not self.locked:
            raise RuntimeError('no talking constraint has been locked yet')
        return self._locked


class WalkingHybridTracker:
    """Follow walking people live in camera, then coast for 5 s after loss."""

    def __init__(self, goal_frame: str, robot_frame: str,
                 retention_seconds: float = WALKING_RETENTION_SECONDS,
                 camera_timeout_seconds: float = WALKING_CAMERA_TIMEOUT_SECONDS):
        self._goal_frame = goal_frame
        self._robot_frame = robot_frame
        self._retention_seconds = float(retention_seconds)
        self._camera_timeout = float(camera_timeout_seconds)
        self._entries = {}

    def is_coasting(self, now: float) -> bool:
        """Whether a walking snapshot is in its post-camera retention window."""
        return any(
            self._camera_timeout < float(now) - entry['last_seen'] < self._retention_seconds
            for entry in self._entries.values()
        )

    def apply(
        self, candidate, people, goal_to_robot,
        observed_at, now: float, measurement_stamp=None,
    ):
        """Return walking predictions up to 5 s from the last RGB detection."""
        now_f = float(now)
        self._entries = {
            tid: entry for tid, entry in self._entries.items()
            if -0.25 <= (now_f - entry['last_seen']) < self._retention_seconds
        }

        live_zones = []
        for zone in candidate.zones:
            if zone.scene_type not in ('passing', 'walking'):
                live_zones.append(zone)
                continue
            track_id = str(zone.track_ids[0]) if zone.track_ids else ''
            last_seen = observed_at.get(track_id) if track_id else None
            previous_entry = self._entries.get(track_id) if track_id else None

            valid_measurement = (
                measurement_stamp is not None
                and last_seen is not None
                and abs(float(measurement_stamp) - float(last_seen)) < 1e-6
                and -0.25 <= now_f - float(measurement_stamp) < self._retention_seconds
            )
            new_measurement = (
                valid_measurement
                and (
                    previous_entry is None
                    or float(measurement_stamp) > previous_entry['snapshot_at']
                )
            )
            if not new_measurement:
                continue

            zone_odom = _transform_field(
                replace(candidate, zones=(zone,)),
                goal_to_robot, self._goal_frame, inverse=True).zones[0]
            person = next((p for p in people if str(p.track_id) == track_id), None)
            vx_odom, vy_odom = (
                rotate_vector(goal_to_robot, person.vx, person.vy, inverse=True)
                if person is not None else (0.0, 0.0))
            self._entries[track_id] = {
                'zone': zone_odom,
                'vx': vx_odom,
                'vy': vy_odom,
                'snapshot_at': float(measurement_stamp),
                'last_seen': float(last_seen),
            }

        for track_id, entry in self._entries.items():
            dt_coast = max(0.0, now_f - entry['snapshot_at'])
            shifted_samples = tuple(
                replace(sample, center=(sample.center[0] + entry['vx'] * dt_coast,
                                        sample.center[1] + entry['vy'] * dt_coast))
                for sample in entry['zone'].trajectory_of_zone)
            shifted_zone = replace(entry['zone'], trajectory_of_zone=shifted_samples)
            robot_zone = _transform_field(
                ConstraintField(
                    timestamp=candidate.timestamp, frame=self._goal_frame,
                    horizon_steps=1, dt=0.0, zones=(shifted_zone,)),
                goal_to_robot, self._robot_frame, inverse=False).zones[0]
            live_zones.append(robot_zone)

        if self.is_coasting(now_f):
            # Protect the retained walking prediction from semantic relabels
            # and unrelated waiting/talking/base zones. This filters the field
            # shared by RL and RViz; it does not filter laser obstacles.
            live_zones = [zone for zone in live_zones
                          if zone.scene_type in ('passing', 'walking')]
        return replace(candidate, zones=tuple(live_zones))


def waiting_only_field(field, observed_at=None, now=None,
                       retention_seconds=ZONE_RETENTION_SECONDS):
    """Keep VLM-confirmed waiting zones until the camera-loss interval ends.

    A talking constraint is latched because it protects the space between a
    pair.  A waiting zone belongs to one tracked person, so it remains live and
    follows the tracker instead of being locked in the odometry frame.
    """
    def retained(zone):
        if zone.scene_type != 'waiting':
            return False
        if observed_at is None:
            return True
        stamp = observed_at.get(str(zone.track_ids[0])) if zone.track_ids else None
        if stamp is None:
            return False
        # Gazebo camera stamps can run slightly ahead of the last /clock tick.
        age = float(now) - float(stamp)
        return -0.25 <= age < retention_seconds

    return replace(field, zones=tuple(zone for zone in field.zones
                                      if retained(zone)))


class DeploymentConstraintFieldNode(Node):
    """Own the live deploy field independently of goal and policy state."""

    def __init__(self):
        super().__init__('social_rl_constraint_field')
        self.declare_parameter('model_path', '')
        self.declare_parameter('env_config', '')
        self.declare_parameter('people_topic_override', '')
        self.declare_parameter(
            'field_topic', '/social_rl/constraint_field')
        self.declare_parameter('publish_zone_markers', True)
        self.declare_parameter(
            'zone_markers_topic', '/social_rl/zone_markers')
        # Seconds after the last RGB observation; finite and > 0, default 1.
        # This holds waiting/talking zones for navigation and RViz, not /people.
        self.declare_parameter('zone_retention_seconds', ZONE_RETENTION_SECONDS)
        # Nonempty ROS topic name; default /people_observations. Only actual
        # detections here reset the hold clock, never coasted /people tracks.
        self.declare_parameter('observations_topic', '/people_observations')

        self._retention_seconds = float(
            self.get_parameter('zone_retention_seconds').value)
        if not math.isfinite(self._retention_seconds) or self._retention_seconds <= 0.0:
            raise ValueError('zone_retention_seconds must be finite and > 0 s')
        observations_topic = str(
            self.get_parameter('observations_topic').value).strip()
        if not observations_topic:
            raise ValueError('observations_topic must be a nonempty ROS topic')
        self._observed_at = {}

        model_path = os.path.expanduser(
            str(self.get_parameter('model_path').value))
        configured_path = str(self.get_parameter('env_config').value)
        config_path = _config_path(model_path, configured_path)
        if not model_path or not os.path.exists(model_path):
            raise RuntimeError(
                f'model_path "{model_path}" does not exist')
        if not os.path.exists(config_path):
            raise RuntimeError(
                f'no env_config.yaml found for model "{model_path}"')

        with open(config_path, 'r') as handle:
            saved = yaml.safe_load(handle) or {}
        env_config = EnvConfig.from_deployment_dict(saved.get('env', {}))
        people_topic_override = str(
            self.get_parameter('people_topic_override').value)
        if people_topic_override:
            env_config.people_topic = people_topic_override
        observation_config = ObservationConfig.from_deployment_dict(
            saved.get('observation', {}))

        self._env_config = env_config
        self._observation_config = observation_config

        # Mock mode: place a fixed waiting zone on map/odom to test robot avoidance
        self.declare_parameter('mock_fixed_waiting', True)
        self.declare_parameter('mock_waiting_x', 2.0)
        self.declare_parameter('mock_waiting_y', 0.0)
        self.declare_parameter('mock_waiting_yaw', math.pi)
        self.declare_parameter('mock_waiting_relative_to_start', True)

        self._mock_fixed_waiting = bool(
            self.get_parameter('mock_fixed_waiting').value)
        self._mock_waiting_x = float(
            self.get_parameter('mock_waiting_x').value)
        self._mock_waiting_y = float(
            self.get_parameter('mock_waiting_y').value)
        self._mock_waiting_yaw = float(
            self.get_parameter('mock_waiting_yaw').value)
        self._mock_waiting_relative_to_start = bool(
            self.get_parameter('mock_waiting_relative_to_start').value)
        self._mock_locked_field = None

        # Mock mode (temporary): override VLM output to `walking` (`passing`)
        # using YOLO-Pose `facing` + fixed speed to test without finetuned VLM.
        self.declare_parameter('mock_walking_gt', False)
        self.declare_parameter('mock_walking_speed', 0.5)
        self._mock_walking_gt = bool(
            self.get_parameter('mock_walking_gt').value)
        self._mock_walking_speed = float(
            self.get_parameter('mock_walking_speed').value)

        # ``people:=ground_truth`` is an explicitly simulation-only launch
        # mode.  It must follow the same Gazebo scenario labels and visibility
        # rules as training/evaluation; routing that topic through the normal
        # VLM cache leaves every ``waiting`` label empty.  The real deployment
        # path remains tracker + VLM below.
        self._simulation_ground_truth = (
            people_topic_override == env_config.ground_truth_people_topic)
        if not self._simulation_ground_truth:
            # /people includes coasted tracks. Memory must outlive that coast,
            # while /people_observations sets the actual camera-loss clock.
            env_config.people_memory_time = self._retention_seconds
            env_config.people_memory_time_still = self._retention_seconds
            self.create_subscription(
                PeopleObservations, observations_topic,
                self._on_observations, 10)
        self._ground_truth = (
            GroundTruthPeople(self, env_config)
            if self._simulation_ground_truth else None)

        self._tf_buffer = Buffer()
        self._tf_listener = TransformListener(self._tf_buffer, self)
        self._bridge = PerceptionBridge(
            self, self._tf_buffer, env_config, observation_config,
            people_provider=self._ground_truth,
            # The ground-truth path needs the scan only for the same occlusion
            # filtering used by training.  The real robot field remains
            # independent of motion messages.
            subscribe_motion=self._simulation_ground_truth,
            subscribe_social=not self._simulation_ground_truth)
        self._field_latch = LockedTalkingField(
            env_config.goal_frame, env_config.robot_frame,
            self._retention_seconds)
        self._walking_tracker = WalkingHybridTracker(
            env_config.goal_frame, env_config.robot_frame,
            WALKING_RETENTION_SECONDS, WALKING_CAMERA_TIMEOUT_SECONDS)
        self._field_pub = self.create_publisher(
            String, str(self.get_parameter('field_topic').value), 10)
        self._marker_pub = None
        if bool(self.get_parameter('publish_zone_markers').value):
            self._marker_pub = self.create_publisher(
                MarkerArray,
                str(self.get_parameter('zone_markers_topic').value), 10)
        self._marker_renderer = FieldMarkerRenderer()
        self.create_timer(env_config.control_period, self._publish_field)
        self.get_logger().info(
            ('ground-truth field mirrors training: '
             f'{env_config.ground_truth_people_topic} + Gazebo scenario -> '
             f'{self.get_parameter("field_topic").value}'
             if self._simulation_ground_truth else
             f'waiting/talking zones retained for '
             f'{self._retention_seconds:.1f} s after camera loss: '
             f'{env_config.people_topic} + '
             f'{env_config.vlm_states_topic} -> '
             f'{self.get_parameter("field_topic").value}'))

    def _on_observations(self, message: PeopleObservations):
        # Unlike /people, this message contains detections from the RGB frame
        # only. Use its camera stamp so coasting cannot restart the hold.
        stamp = (float(message.header.stamp.sec)
                 + float(message.header.stamp.nanosec) * 1e-9)
        for person in message.people:
            self._observed_at[person.id] = stamp

    def _publish_field(self):
        try:
            now = self.get_clock().now().nanoseconds * 1e-9
            if self._mock_fixed_waiting:
                goal_to_robot = self._bridge.goal_transform()
                if self._mock_locked_field is None:
                    cfg = self._observation_config.constraint_field
                    sigma_h, sigma_s, sigma_r = _waiting_sigmas(
                        cfg.waiting_distance, 1.0, cfg)
                    weight = cfg.weight_for('waiting')

                    if self._mock_waiting_relative_to_start:
                        sample = ZoneSample(
                            t=0.0, shape='gaussian',
                            center=(self._mock_waiting_x, self._mock_waiting_y),
                            size=(sigma_h, sigma_s, sigma_r),
                            weight=weight,
                            orientation=self._mock_waiting_yaw)
                        zone = Zone(
                            zone_id='mock_waiting_1',
                            track_ids=('mock_wait_1',),
                            scene_type='waiting',
                            hardness='soft',
                            confidence=1.0,
                            valid_from=0.0,
                            valid_to=0.0,
                            trajectory_of_zone=(sample,))
                        init_field = ConstraintField(
                            timestamp=now, frame=self._env_config.robot_frame,
                            horizon_steps=1, dt=0.0, zones=(zone,))
                        self._mock_locked_field = _transform_field(
                            init_field, goal_to_robot, self._env_config.goal_frame,
                            inverse=True)
                    else:
                        sample = ZoneSample(
                            t=0.0, shape='gaussian',
                            center=(self._mock_waiting_x, self._mock_waiting_y),
                            size=(sigma_h, sigma_s, sigma_r),
                            weight=weight,
                            orientation=self._mock_waiting_yaw)
                        zone = Zone(
                            zone_id='mock_waiting_1',
                            track_ids=('mock_wait_1',),
                            scene_type='waiting',
                            hardness='soft',
                            confidence=1.0,
                            valid_from=0.0,
                            valid_to=0.0,
                            trajectory_of_zone=(sample,))
                        self._mock_locked_field = ConstraintField(
                            timestamp=now, frame=self._env_config.goal_frame,
                            horizon_steps=1, dt=0.0, zones=(zone,))
                    center = self._mock_locked_field.zones[0].trajectory_of_zone[0].center
                    self.get_logger().info(
                        f'Mock fixed waiting zone locked at ({center[0]:.2f}, {center[1]:.2f}) '
                        f'in {self._env_config.goal_frame}')

                field = _transform_field(
                    self._mock_locked_field, goal_to_robot,
                    self._env_config.robot_frame, inverse=False)
                marker_field = self._mock_locked_field
            # Hold extension is disabled; locked zones expire after the configured duration.
            # elif not self._simulation_ground_truth:
            #     self._field_latch.note_observations(self._observed_at, now)
            if not self._mock_fixed_waiting and self._field_latch.expire_if_due(now):
                # Keep unrelated waiting memory. try_lock() rejects this old
                # pair until the camera actually sees both IDs again.
                self.get_logger().info(
                    'talking constraint expired after camera-loss retention')
            if not self._mock_fixed_waiting:
                if self._simulation_ground_truth:
                    # Training does not discard soft zones: a ``waiting`` person
                    # is a soft Gaussian, but it is still part of the CNN input.
                    # Publishing the full field here keeps the simulation test
                    # faithful to the checkpoint rather than to the real VLM
                    # deployment policy below.
                    field = self._bridge.deployment_constraint_field()
                elif not self._field_latch.locked:
                    candidate = self._bridge.deployment_constraint_field()
                    people = self._bridge.last_people
                    if self._mock_walking_gt:
                        people = [
                            replace(
                                person,
                                vx=self._mock_walking_speed * math.cos(person.facing),
                                vy=self._mock_walking_speed * math.sin(person.facing),
                                scene_type='passing',
                                scene_confidence=1.0,
                            )
                            for person in people
                        ]
                        candidate = compile_zones(
                            people, self._observation_config.constraint_field)
                    goal_to_robot = self._bridge.goal_transform()
                    people_message = getattr(self._bridge, 'people', None)
                    measurement_stamp = None
                    if people_message is not None:
                        stamp = people_message.header.stamp
                        measurement_stamp = float(stamp.sec) + float(stamp.nanosec) * 1e-9

                    walking_field = self._walking_tracker.apply(
                        candidate, people, goal_to_robot,
                        self._observed_at, now,
                        measurement_stamp=measurement_stamp,
                    )
                    if self._walking_tracker.is_coasting(now):
                        # Do not let a new waiting/talking latch preempt the
                        # five-second walking prediction after camera loss.
                        field = walking_field
                    elif not self._field_latch.try_lock(
                            candidate, goal_to_robot, now, self._observed_at):
                        # Walking follows live in camera and coasts 5 s after
                        # last RGB detection; base follows live detections.
                        field = walking_field
                    else:
                        self.get_logger().info(
                            f'locked new {self._field_latch.scene_type} constraint; holding it until '
                            f'{self._retention_seconds:.1f} s after leaving '
                            'the camera')
                        field = self._field_latch.for_robot(goal_to_robot)
                else:
                    # Only TF remains live: the zone stays fixed in odom while the
                    # robot-frame coordinates change as the robot moves.
                    field = self._field_latch.for_robot(
                        self._bridge.goal_transform())
        except RuntimeError as error:
            self.get_logger().warn(str(error), throttle_duration_sec=5.0)
            return

        message = String()
        message.data = field_to_json(field)
        self._field_pub.publish(message)
        if self._marker_pub is not None:
            if not self._mock_fixed_waiting:
                marker_field = (
                    self._field_latch.for_visualization()
                    if self._field_latch.locked else field)
            # The locked geometry is already fixed in odom. A zero stamp asks
            # RViz for the latest map -> odom transform instead of requiring
            # an exact transform at this timer tick, which avoids extrapolation
            # drops while leaving the RL field and policy input unchanged.
            markers = self._marker_renderer.render(
                marker_field, TimeMsg())
            self._marker_pub.publish(markers)


def main(args=None):
    rclpy.init(args=args)
    node = DeploymentConstraintFieldNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
