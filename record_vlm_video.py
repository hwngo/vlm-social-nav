#!/usr/bin/env python3
"""
ROS 2 Video Recorder Node for VLM Dataset Collection.

Subscribes to the annotated YOLO image topic, decodes frames via cv_bridge,
and records an MP4 video file classified by the given action label.
Ensures safe release of the video writer upon Ctrl+C / SIGINT.
"""

import argparse
from datetime import datetime
import os
import signal
import sys

import cv2
from cv_bridge import CvBridge, CvBridgeError
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import QoSHistoryPolicy, QoSProfile, QoSReliabilityPolicy
from sensor_msgs.msg import Image


class VlmVideoRecorderNode(Node):
    """
    ROS 2 Node that records frames from the YOLO annotated image topic
    into an MP4 video file using OpenCV VideoWriter.
    """

    def __init__(self, label: str = 'default', topic: str = '/social_perception/annotated_image',
                 fps: float = 15.0, output_root: str = 'vlm_dataset'):
        super().__init__('record_vlm_video')

        self.label = label
        self.topic = topic
        self.fps = fps
        self.output_root = output_root

        self.bridge = CvBridge()
        self.writer = None
        self.video_filepath = None
        self.frame_count = 0
        self.start_time = None
        self.is_recording = False

        # Create destination directory: vlm_dataset/<label>/
        self.save_dir = os.path.join(self.output_root, self.label)
        os.makedirs(self.save_dir, exist_ok=True)

        # Generate unique timestamped filename: <label>_YYYYMMDD_HHMMSS.mp4
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f"{self.label}_{timestamp}.mp4"
        self.video_filepath = os.path.join(self.save_dir, filename)

        # Best-effort / reliable QoS compatible with camera and debug publishers
        qos_profile = QoSProfile(
            reliability=QoSReliabilityPolicy.BEST_EFFORT,
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=10
        )

        self.subscription = self.create_subscription(
            Image,
            self.topic,
            self.image_callback,
            qos_profile
        )

        self.get_logger().info('=' * 60)
        self.get_logger().info('VLM Video Recorder Node initialized')
        self.get_logger().info(f'Subscribing to: {self.topic}')
        self.get_logger().info(f'Label:          {self.label}')
        self.get_logger().info(f'Target FPS:     {self.fps:.1f}')
        self.get_logger().info(f'Output file:    {self.video_filepath}')
        self.get_logger().info('Waiting for first frame...')
        self.get_logger().info('=' * 60)

    def image_callback(self, msg: Image):
        """Callback for incoming image messages."""
        try:
            # Convert ROS Image message to OpenCV BGR image
            frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        except CvBridgeError as e:
            self.get_logger().error(f'CvBridge error: {e}')
            return
        except Exception as e:
            self.get_logger().error(f'Unexpected error decoding image: {e}')
            return

        # Initialize VideoWriter on the first received frame
        if self.writer is None:
            height, width = frame.shape[:2]
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            self.writer = cv2.VideoWriter(self.video_filepath, fourcc, self.fps, (width, height))

            if not self.writer.isOpened():
                self.get_logger().error(f'Failed to open VideoWriter for {self.video_filepath}')
                return

            self.is_recording = True
            self.start_time = self.get_clock().now()
            self.get_logger().info(
                f'VideoWriter started: resolution {width}x{height} @ {self.fps:.1f} FPS'
            )
            self.get_logger().info(f'Recording in progress... Press Ctrl+C to stop.')

        # Write frame to video
        self.writer.write(frame)
        self.frame_count += 1

        # Periodic logging every 30 frames (~2 seconds at 15 FPS)
        if self.frame_count % 30 == 0:
            elapsed_sec = (self.get_clock().now() - self.start_time).nanoseconds / 1e9
            actual_fps = self.frame_count / elapsed_sec if elapsed_sec > 0 else 0.0
            self.get_logger().info(
                f'Recorded {self.frame_count} frames | Elapsed: {elapsed_sec:.1f}s '
                f'(~{actual_fps:.1f} FPS)'
            )

    def release_video(self):
        """Safely release the VideoWriter and print summary."""
        if self.writer is not None:
            if self.writer.isOpened():
                self.writer.release()
                self.get_logger().info('VideoWriter safely released.')
            self.writer = None

            if self.start_time is not None:
                duration_sec = (self.get_clock().now() - self.start_time).nanoseconds / 1e9
            else:
                duration_sec = 0.0

            file_size_mb = 0.0
            if os.path.exists(self.video_filepath):
                file_size_mb = os.path.getsize(self.video_filepath) / (1024 * 1024)

            self.get_logger().info('=' * 60)
            self.get_logger().info('RECORDING COMPLETED SUMMARY:')
            self.get_logger().info(f'File saved to:    {self.video_filepath}')
            self.get_logger().info(f'Total frames:     {self.frame_count}')
            self.get_logger().info(f'Total duration:   {duration_sec:.2f} s')
            self.get_logger().info(f'File size:        {file_size_mb:.2f} MB')
            self.get_logger().info('=' * 60)
        else:
            self.get_logger().warn('No frames received. No video file was written.')


def main():
    parser = argparse.ArgumentParser(description='Record YOLO annotated stream to MP4 video.')
    parser.add_argument(
        '--label',
        type=str,
        default='default',
        help='Action label for categorization (e.g. talking, viewing, default)'
    )
    parser.add_argument(
        '--topic',
        type=str,
        default='/social_perception/annotated_image',
        help='ROS 2 Image topic with YOLO bounding boxes (default: /social_perception/annotated_image)'
    )
    parser.add_argument(
        '--fps',
        type=float,
        default=15.0,
        help='Target recording FPS matching camera stream (default: 15.0)'
    )
    parser.add_argument(
        '--output-dir',
        type=str,
        default='vlm_dataset',
        help='Root directory for dataset storage (default: vlm_dataset)'
    )

    args, ros_args = parser.parse_known_args()

    rclpy.init(args=ros_args)
    node = VlmVideoRecorderNode(
        label=args.label,
        topic=args.topic,
        fps=args.fps,
        output_root=args.output_dir
    )

    # Intercept SIGINT/SIGTERM cleanly
    def handle_signal(sig, frame):
        node.get_logger().info('Shutdown signal received (Ctrl+C). Stopping...')
        rclpy.shutdown()

    signal.signal(signal.SIGINT, handle_signal)
    signal.signal(signal.SIGTERM, handle_signal)

    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        # Guarantee VideoWriter is closed and file integrity is preserved
        node.release_video()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()

