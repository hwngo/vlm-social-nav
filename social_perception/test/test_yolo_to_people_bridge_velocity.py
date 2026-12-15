"""Regression tests for the map-frame velocity published to sfm_nmpc."""

import importlib.util
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch


SCRIPT = Path(__file__).resolve().parents[2] / 'yolo_to_people_bridge.py'


def load_bridge():
    """Load the bridge with lightweight stand-ins for ROS message classes."""
    class FakeNode:
        pass

    class FakePerson:
        def __init__(self):
            self.name = ''
            self.position = SimpleNamespace(x=0.0, y=0.0, z=0.0)
            self.velocity = SimpleNamespace(x=0.0, y=0.0, z=0.0)

    class FakePeople:
        def __init__(self):
            self.header = SimpleNamespace(
                frame_id='', stamp=SimpleNamespace(sec=0, nanosec=0))
            self.people = []

    rclpy = ModuleType('rclpy')
    rclpy.__path__ = []
    rclpy_node = ModuleType('rclpy.node')
    rclpy_node.Node = FakeNode
    people_msgs = ModuleType('people_msgs')
    people_msgs.__path__ = []
    people_msgs_msg = ModuleType('people_msgs.msg')
    people_msgs_msg.People = FakePeople
    people_msgs_msg.Person = FakePerson
    social_perception = ModuleType('social_perception')
    social_perception.__path__ = []
    social_perception_msg = ModuleType('social_perception.msg')
    social_perception_msg.People = object
    modules = {
        'rclpy': rclpy,
        'rclpy.node': rclpy_node,
        'people_msgs': people_msgs,
        'people_msgs.msg': people_msgs_msg,
        'social_perception': social_perception,
        'social_perception.msg': social_perception_msg,
    }
    spec = importlib.util.spec_from_file_location('bridge_under_test', SCRIPT)
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, modules):
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
    return module


MODULE = load_bridge()


def tracked_person(x, y, vx=50.0, vy=-50.0):
    return SimpleNamespace(
        id='person_1',
        pose=SimpleNamespace(
            position=SimpleNamespace(x=x, y=y, z=0.0)),
        velocity=SimpleNamespace(
            linear=SimpleNamespace(x=vx, y=vy),
            angular=SimpleNamespace(z=0.0)))


def tracked_message(frame_id, sec, nanosec, x, y):
    return SimpleNamespace(
        header=SimpleNamespace(
            frame_id=frame_id,
            stamp=SimpleNamespace(sec=sec, nanosec=nanosec)),
        people=[tracked_person(x, y)])


class BridgeVelocityTest(unittest.TestCase):
    def setUp(self):
        self.bridge = object.__new__(MODULE.YoloToPeopleBridge)
        self.bridge.previous_positions = {}
        self.bridge.previous_frame_id = None
        self.bridge.latest_message = None

    def publish_sample(self, frame_id, stamp, x, y):
        sec = int(stamp)
        nanosec = round((stamp - sec) * 1_000_000_000)
        self.bridge.people_callback(
            tracked_message(frame_id, sec, nanosec, x, y))
        return self.bridge.latest_message.people[0].velocity

    def test_derives_ema_velocity_and_ignores_input_velocity(self):
        self.publish_sample('map', 1.0, 0.0, 0.0)
        velocity = self.publish_sample('map', 1.01, 0.01, 0.0)

        # EMA position delta is 0.45 * 0.01 m; dt is floored at 0.02 s.
        self.assertAlmostEqual(velocity.x, 0.225)
        self.assertAlmostEqual(velocity.y, 0.0)

    def test_clamps_vector_speed_to_limit(self):
        self.publish_sample('odom', 1.0, 0.0, 0.0)
        velocity = self.publish_sample('odom', 1.1, 1.0, 1.0)

        self.assertAlmostEqual((velocity.x ** 2 + velocity.y ** 2) ** 0.5, 1.5)
        self.assertAlmostEqual(velocity.x, velocity.y)

    def test_deadband_and_non_map_frames_produce_zero_velocity(self):
        self.publish_sample('map', 1.0, 0.0, 0.0)
        velocity = self.publish_sample('map', 1.1, 0.01, 0.0)
        self.assertEqual((velocity.x, velocity.y), (0.0, 0.0))

        self.publish_sample('camera_link', 2.0, 0.0, 0.0)
        velocity = self.publish_sample('camera_link', 2.1, 1.0, 0.0)
        self.assertEqual((velocity.x, velocity.y), (0.0, 0.0))


if __name__ == '__main__':
    unittest.main()
