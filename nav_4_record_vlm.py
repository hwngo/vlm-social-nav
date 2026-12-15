#!/usr/bin/env python3
"""Social-nav data collection: bam 2 nguoi trong khung hinh + tien/lui lap lai.

Chay: source /opt/ros/humble/setup.bash && source install/setup.bash && python3 nav_4_record_vlm.py
"""
import math
import time

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import LaserScan, CameraInfo
from geometry_msgs.msg import Twist, TwistStamped
from social_perception.msg import PeopleObservations

# ======================= THAM SO (CHINH O DAY) =======================
PEOPLE_TOPIC = "/people_observations"  # Topic nhan dang nguoi chuan tu social_perception
SCAN_TOPIC = "/scan"
CMD_VEL_TOPIC = "/cmd_vel"
CAMERA_INFO_TOPIC = "/camera/color/camera_info"
USE_STAMPED = False        # True neu /cmd_vel la TwistStamped
CONTROL_HZ = 20.0

IMG_WIDTH = 424.0          # do rong anh mac dinh (se tu dong cap nhat theo camera thuc te)
STRAIGHT_RATIO = 0.40      # Ti le vung chay thang o giua anh (0.40 = 40% giua, chia deu 1.5 phan trai, 2 phan giua, 1.5 phan phai)
N_PEOPLE = 1               # so nguoi can detect trong khung hinh

# Xoay giu nguoi trong khung hinh
MAX_YAW = 0.50             # rad/s, toc do xoay du lon de dong co vuot ma sat (khong bi giat)
MIN_YAW = 0.35             # rad/s, toc do xoay toi thieu de banh xe quay duoc
KP_YAW = 1.2               # he so xoay theo do lech tam cx
GATE_W = 0.45              # rad/s, neu xoay lon hon nguong nay moi giam nhe toc do tien/lui

# Tinh tien/lui (m, m/s) - THAM SO VAN TOC DE DANG DIEU CHINH O DAY
V_APPROACH = 0.2         # van toc tien lai gan (m/s)
V_RETREAT = 0.2          # van toc lui ra xa (m/s)
D_NEAR = 3.0               # 2.0 lai gan toi khoang cach nay thi dung (m)
D_FAR = 4.5                # 3.5 lui toi khoang cach nay thi dung (m)
DWELL_TIME = 3.0           # s dung yen ghi hinh moi lan cham D_NEAR / D_FAR

# Gia toc toi da (ramp cho chuyen dong em)
ACC_LIN = 0.40             # m/s^2 (phu hop voi van toc 0.4 m/s)
ACC_ANG = 0.80             # rad/s^2

# Mat nguoi
LOST_TIMEOUT = 0.5         # s khong thay du nguoi thi vao che do HOLD
HOLD_YAW = 0.15            # rad/s xoay cham ve huong nhin thay cuoi cung
HOLD_ROTATE_TIME = 3.0     # s xoay tim kiem toi da roi dung cho

# An toan LiDAR (toi uu cho hanh lang hep)
FRONT_STOP = 0.4          # m, chan tien neu vat can phia truoc gan hon (0.35m - 0.4m)
REAR_STOP = 0.4           # m, chan lui neu vat can phia sau gan hon (0.35m - 0.4m)
SECTOR_HALF_DEG = 15.0     # nua goc cua vung kiem tra truoc/sau (15 do de tranh quet vach hanh lang)
SCAN_FRONT_RAD = 1.5708    # huong truoc robot tren frame /scan (+pi/2 rad khop voi laser_pose yaw -1.57)
SCAN_TIMEOUT = 1.0         # s khong co scan thi dung han
# =====================================================================


def clamp(x, lo, hi):
    return max(lo, min(hi, x))


def ramp(cur, target, max_step):
    return cur + clamp(target - cur, -max_step, max_step)


def parse_people(msg):
    """Doc PeopleObservations -> list cac nguoi voi bbox pixel va khoang cach z (m)."""
    out = []
    for p in msg.people:
        if p.distance_m <= 0.0 or not math.isfinite(p.distance_m):
            continue
        out.append({
            "x_min": float(p.bbox_x_min),
            "x_max": float(p.bbox_x_max),
            "cx": float((p.bbox_x_min + p.bbox_x_max) / 2.0),
            "z": float(p.distance_m),
        })
    return out


class SocialNavNode(Node):
    def __init__(self):
        super().__init__("social_nav_node")
        self.create_subscription(PeopleObservations, PEOPLE_TOPIC, self.on_people, 10)
        self.create_subscription(LaserScan, SCAN_TOPIC, self.on_scan, 10)
        self.create_subscription(CameraInfo, CAMERA_INFO_TOPIC, self.on_camera_info, 10)
        msg_type = TwistStamped if USE_STAMPED else Twist
        self.pub = self.create_publisher(msg_type, CMD_VEL_TOPIC, 10)

        self.img_width = float(IMG_WIDTH)
        self.people = []
        self.t_people = 0.0
        self.last_ex = 0.0
        self.front = float("inf")
        self.rear = float("inf")
        self.t_scan = 0.0
        self.first_scan_logged = False
        self.first_people_logged = False

        self.state = "WAIT"
        self.t_state = time.time()
        self.t_lost = None
        self.cur_v = 0.0
        self.cur_w = 0.0
        self.last_log_time = 0.0

        self.get_logger().info("=" * 60)
        self.get_logger().info(">>> [KHOI DONG] Node SocialNavNode da chay!")
        self.get_logger().info(f"    Sub: People=[{PEOPLE_TOPIC}], LiDAR=[{SCAN_TOPIC}], Info=[{CAMERA_INFO_TOPIC}]")
        self.get_logger().info(f"    Pub: [{CMD_VEL_TOPIC}] (Hz: {CONTROL_HZ})")
        self.get_logger().info(f"    Ti le vung thang: {int(STRAIGHT_RATIO*100)}% o giua anh (co gian theo IMG_WIDTH)")
        self.get_logger().info("=" * 60)

        self.create_timer(1.0 / CONTROL_HZ, self.loop)

    # ---------------- input ----------------
    def on_camera_info(self, msg):
        if msg.width > 0 and msg.width != self.img_width:
            self.img_width = float(msg.width)
            self.get_logger().info(f"[CAMERA INFO] Tu dong cap nhat IMG_WIDTH = {int(self.img_width)}px")

    def on_people(self, msg):
        try:
            self.people = parse_people(msg)
        except Exception as e:
            self.get_logger().warn(f"parse loi /people_observations: {e}")
            return
        self.t_people = time.time()
        if not self.first_people_logged:
            self.first_people_logged = True
            self.get_logger().info(f"[PERCEPTION OK] Nhan /people_observations: {len(self.people)} nguoi hop le")

    def sector_min(self, msg, center):
        half = math.radians(SECTOR_HALF_DEG)
        best = float("inf")
        for i, r in enumerate(msg.ranges):
            if not math.isfinite(r) or r < msg.range_min:
                continue
            a = msg.angle_min + i * msg.angle_increment - center
            a = math.atan2(math.sin(a), math.cos(a))
            if abs(a) <= half and r < best:
                best = r
        return best

    def on_scan(self, msg):
        self.front = self.sector_min(msg, SCAN_FRONT_RAD)
        self.rear = self.sector_min(msg, SCAN_FRONT_RAD + math.pi)
        self.t_scan = time.time()
        if not self.first_scan_logged:
            self.first_scan_logged = True
            self.get_logger().info(f"[LIDAR OK] Nhan /scan: Can truoc={self.front:.2f}m, Can sau={self.rear:.2f}m")

    # ---------------- control ----------------
    def set_state(self, s, now, d=None):
        d_str = f" (cu ly d={d:.2f}m)" if d is not None else ""
        self.get_logger().info(f"==> [CHUYEN TRANG THAI] {self.state} -> {s}{d_str}")
        self.state = s
        self.t_state = now

    def loop(self):
        now = time.time()
        dt = 1.0 / CONTROL_HZ
        fresh = (now - self.t_people < LOST_TIMEOUT
                 and len(self.people) == N_PEOPLE)

        v_t, w_t = 0.0, 0.0
        turn_dir = "DUNG"
        reason_v0 = []

        # Rang buoc ranh gioi theo ti le chieu rong anh (IMG_WIDTH)
        w_img = self.img_width
        center_x = w_img / 2.0
        deadband_px = (w_img * STRAIGHT_RATIO) / 2.0
        left_boundary = center_x - deadband_px   # Nguong trai (vi du 30% chieu rong anh)
        right_boundary = center_x + deadband_px  # Nguong phai (vi du 70% chieu rong anh)

        if not fresh:
            # HOLD: dung tinh tien, xoay cham ve phia nguoi cuoi cung thay
            if self.t_lost is None:
                self.t_lost = now
            if self.state != "WAIT" and now - self.t_lost < HOLD_ROTATE_TIME:
                w_t = -math.copysign(HOLD_YAW, self.last_ex)
                turn_dir = "TIM TRAI" if w_t > 0 else "TIM PHAI"
            self.t_state = now  # reset bo dem dwell trong luc mat nguoi

            if len(self.people) != N_PEOPLE:
                reason_v0.append(f"Chua du {N_PEOPLE} nguoi (hien tai: {len(self.people)})")
            elif now - self.t_people >= LOST_TIMEOUT:
                reason_v0.append(f"Mat tin hieu nguoi > {LOST_TIMEOUT}s")
        else:
            self.t_lost = None
            avg_cx = sum(p["cx"] for p in self.people) / len(self.people)
            d = sum(p["z"] for p in self.people) / len(self.people)

            # Do lech chuan hoa (-1..1) de luu huong tim kiem neu mat nguoi
            self.last_ex = (avg_cx - center_x) / center_x

            # Xoay giu nguoi trong khung hinh:
            # - avg_cx < left_boundary: QUAY TRAI
            # - avg_cx > right_boundary: QUAY PHAI
            # - con lai (trong 2 phan o giua): THANG
            if avg_cx < left_boundary:
                err_norm = (left_boundary - avg_cx) / max(1.0, left_boundary)
                speed_w = clamp(MIN_YAW + KP_YAW * err_norm, MIN_YAW, MAX_YAW)
                w_t = speed_w        # lech trai -> quay trai (w > 0)
                turn_dir = "QUAY TRAI"
            elif avg_cx > right_boundary:
                err_norm = (avg_cx - right_boundary) / max(1.0, w_img - right_boundary)
                speed_w = clamp(MIN_YAW + KP_YAW * err_norm, MIN_YAW, MAX_YAW)
                w_t = -speed_w       # lech phai -> quay phai (w < 0)
                turn_dir = "QUAY PHAI"
            else:
                w_t = 0.0
                turn_dir = "THANG"

            # May trang thai tien/lui
            if self.state == "WAIT":
                self.set_state("APPROACH", now, d)
            elif self.state == "APPROACH" and d <= D_NEAR:
                self.set_state("DWELL_NEAR", now, d)
            elif self.state == "DWELL_NEAR" and now - self.t_state > DWELL_TIME:
                self.set_state("RETREAT", now, d)
            elif self.state == "RETREAT" and d >= D_FAR:
                self.set_state("DWELL_FAR", now, d)
            elif self.state == "DWELL_FAR" and now - self.t_state > DWELL_TIME:
                self.set_state("APPROACH", now, d)

            if self.state == "APPROACH":
                v_t = V_APPROACH
            elif self.state == "RETREAT":
                v_t = -V_RETREAT
            elif "DWELL" in self.state:
                rem = max(0.0, DWELL_TIME - (now - self.t_state))
                reason_v0.append(f"Dung yen ghi hinh ({self.state}, con {rem:.1f}s)")

            # Uu tien do muot: chi giam nhe toc do tinh tien neu dang phai xoay gat
            if abs(w_t) > GATE_W:
                v_t *= clamp(1.0 - (abs(w_t) - GATE_W) / (MAX_YAW - GATE_W + 1e-5) * 0.5, 0.5, 1.0)

        # An toan LiDAR (ghi de moi lenh)
        scan_ok = now - self.t_scan < SCAN_TIMEOUT
        if not scan_ok:
            v_t = 0.0
            reason_v0.append("Mat tin hieu LiDAR (/scan khong den hoac bi cham)")
        if v_t > 0 and self.front < FRONT_STOP:
            v_t = 0.0
            reason_v0.append(f"Chan tien: Can truoc qua gan ({self.front:.2f}m < {FRONT_STOP}m)")
        if v_t < 0 and self.rear < REAR_STOP:
            v_t = 0.0
            reason_v0.append(f"Chan lui: Can sau qua gan ({self.rear:.2f}m < {REAR_STOP}m)")

        # Ramp gia toc roi publish
        self.cur_v = ramp(self.cur_v, v_t, ACC_LIN * dt)
        self.cur_w = ramp(self.cur_w, w_t, ACC_ANG * dt)
        self.publish(self.cur_v, self.cur_w)

        # Log dinh ky moi 1 giay de theo doi
        if now - self.last_log_time >= 1.0:
            self.last_log_time = now
            d_info = f"{sum(p['z'] for p in self.people)/len(self.people):.2f}m" if self.people else "N/A"
            if self.people:
                avg_cx_val = int(sum(p['cx'] for p in self.people)/len(self.people))
                cx_info = f"cx={avg_cx_val}px [Thang: {int(left_boundary)}..{int(right_boundary)}px]"
            else:
                cx_info = "cx=N/A"
            why_str = f" | Luu y: {', '.join(reason_v0)}" if reason_v0 else ""
            self.get_logger().info(
                f"[{self.state}] Nguoi: {len(self.people)}/{N_PEOPLE} (d={d_info}, {cx_info}) | "
                f"LiDAR: T={self.front:.2f}m, S={self.rear:.2f}m | "
                f"Cmd: v={self.cur_v:+.2f}, w={self.cur_w:+.2f} [{turn_dir}]{why_str}"
            )

    def publish(self, v, w):
        if USE_STAMPED:
            m = TwistStamped()
            m.header.stamp = self.get_clock().now().to_msg()
            m.twist.linear.x = v
            m.twist.angular.z = w
        else:
            m = Twist()
            m.linear.x = v
            m.angular.z = w
        self.pub.publish(m)


def main():
    rclpy.init()
    node = SocialNavNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.publish(0.0, 0.0)
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
