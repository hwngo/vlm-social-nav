#!/usr/bin/env python3
"""Bridge tracked YOLO people to the people_msgs type consumed by sfm_nmpc."""

import math

import rclpy
from people_msgs.msg import People, Person
from rclpy.node import Node
from social_perception.msg import People as TrackedPeople

VELOCITY_EMA_ALPHA = 0.45
MIN_VELOCITY_DT = 0.02
MAX_PEOPLE_SPEED = 1.5
VELOCITY_DEADBAND = 0.08


class YoloToPeopleBridge(Node):
    """Convert /people/tracks into people_msgs/People on /sfm_people."""

    def __init__(self):
        super().__init__('yolo_to_people_bridge')
        # rclpy declares use_sim_time (default false); set true for simulation.

        self.publisher = self.create_publisher(People, '/sfm_people', 10)
        self.subscription = self.create_subscription(
            TrackedPeople, '/people/tracks', self.people_callback, 10)
        self.latest_message = None
        self.previous_positions = {}
        self.previous_frame_id = None
        self.timer = self.create_timer(1.0 / 20.0, self.publish_latest)

    @staticmethod
    def stamp_seconds(stamp):
        return stamp.sec + stamp.nanosec * 1e-9

    def people_callback(self, tracked_people):
        frame_id = tracked_people.header.frame_id
        if frame_id != self.previous_frame_id:
            self.previous_positions.clear()
            self.previous_frame_id = frame_id

        stamp = self.stamp_seconds(tracked_people.header.stamp)
        converted = People()
        converted.header.frame_id = frame_id
        converted.header.stamp.sec = tracked_people.header.stamp.sec
        converted.header.stamp.nanosec = tracked_people.header.stamp.nanosec
        current_positions = {}

        for tracked_person in tracked_people.people:
            person = Person()
            person.name = tracked_person.id
            person.position.x = tracked_person.pose.position.x
            person.position.y = tracked_person.pose.position.y
            person.position.z = tracked_person.pose.position.z

            source_velocity = getattr(tracked_person, 'velocity', None)
            previous = self.previous_positions.get(person.name)
            filtered_x = person.position.x
            filtered_y = person.position.y
            # Derive planar velocity only from positions in a fixed world frame.
            if frame_id.lstrip('/') in ('map', 'odom') and previous is not None:
                dt = max(stamp - previous[2], MIN_VELOCITY_DT)
                filtered_x = (
                    VELOCITY_EMA_ALPHA * person.position.x
                    + (1.0 - VELOCITY_EMA_ALPHA) * previous[0])
                filtered_y = (
                    VELOCITY_EMA_ALPHA * person.position.y
                    + (1.0 - VELOCITY_EMA_ALPHA) * previous[1])
                vx = (filtered_x - previous[0]) / dt
                vy = (filtered_y - previous[1]) / dt
                speed = math.hypot(vx, vy)
                if speed > MAX_PEOPLE_SPEED:
                    scale = MAX_PEOPLE_SPEED / speed
                    vx *= scale
                    vy *= scale
                elif speed < VELOCITY_DEADBAND:
                    vx = 0.0
                    vy = 0.0
            else:
                vx = 0.0
                vy = 0.0

            person.velocity.x = vx
            person.velocity.y = vy
            # sfm_nmpc interprets people_msgs velocity.z as angular velocity.
            angular_velocity = getattr(source_velocity, 'angular', None)
            person.velocity.z = (
                angular_velocity.z if angular_velocity is not None else 0.0)

            converted.people.append(person)
            current_positions[person.name] = (
                filtered_x, filtered_y, stamp)

        self.previous_positions = current_positions
        self.latest_message = converted

    def publish_latest(self):
        if self.latest_message is not None:
            self.publisher.publish(self.latest_message)


def main(args=None):
    rclpy.init(args=args)
    node = YoloToPeopleBridge()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
