#ROS 2 node: /recordings (p7_cpp_recorder) -> /echo_scan (sensor_msgs/LaserScan) in frame mic_array.
#64 beams from -180 deg in 5.625 deg steps, range inf = nothing, NaN = unsure or untrained direction (REP 117), intensities = sigma (m, uncertainty).
#Audio is subscribed best effort: a slow reliable reader makes the recorder wait and its mics overflow (seen on
#the Jetson). A worker thread does the processing, so receiving never waits for a scan. Every new chirp joins
#the sync, only the newest gets a scan: if the CPU is slower than the chirps, pings are skipped, not queued.
import os
import threading
import time

import numpy as np
import rclpy
from echo_core import config
from nav_msgs.msg import Odometry
from p7_interfaces.msg import MicRecordings
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import LaserScan, Temperature

from p7_echo_scan.scanner import EchoScanner


class EchoScanNode(Node):

    def __init__(self):
        super().__init__("echo_scan")
        model_dir = self.declare_parameter("model_dir", "/home/p7-echolocation/models/echo_unet").value
        self.frame_id = self.declare_parameter("frame_id", "mic_array").value
        self.temperature_c = self.declare_parameter("temperature_c", 20.0).value  #until /temperature arrives
        threads = self.declare_parameter("threads", 4).value
        self.scanner = EchoScanner(model_dir, threads)
        self.get_logger().info(f"model {os.path.abspath(model_dir)} on {self.scanner.device}")
        audio_qos = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST, depth=200)
        self.create_subscription(MicRecordings, "recordings", self.on_audio, audio_qos)
        self.create_subscription(Temperature, "temperature", self.on_temperature, 10)
        if self.scanner.motion:  #motion models: /odom of each ping (Spot's body pose, as in training)
            self.create_subscription(Odometry, "odom", self.on_odom, 10)
            self.get_logger().info(f"motion model (MOTION={self.scanner.motion}): needs /odom, without it pings are not moved")
        self.publisher = self.create_publisher(LaserScan, "echo_scan", 10)
        self.lock = threading.Lock()  #the audio buffer: written by on_audio, read by the worker
        self.scans = 0
        threading.Thread(target=self.worker, daemon=True).start()

    def on_audio(self, msg):
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        with self.lock:
            self.scanner.add([r.first_sample for r in msg.recordings], [r.data for r in msg.recordings], stamp)

    def on_odom(self, msg):
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        yaw = np.arctan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        with self.lock:
            self.scanner.odom.append((msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9, p.x, p.y, yaw))

    def on_temperature(self, msg):
        self.temperature_c = msg.temperature

    def worker(self):
        while rclpy.ok():
            newest = None
            with self.lock:
                while (chirp := self.scanner.next_chirp()) is not None:
                    t = self.scanner.chirp_time(chirp)
                    newest = (self.scanner.sync(chirp), t, self.scanner.pose_at(t))
            direct = self.scanner.direct() if newest else None
            if direct is None:
                time.sleep(0.02)  #no new ping, or still warming up (first per-mic templates)
                continue
            self.publish(*newest[:2], self.scanner.scan(newest[0], direct, self.temperature_c, newest[2]))

    def publish(self, ping, t, scan):
        ranges, sigma = scan
        msg = LaserScan()
        msg.header.stamp.sec, msg.header.stamp.nanosec = int(t), int((t % 1) * 1e9)
        msg.header.frame_id = self.frame_id
        msg.angle_min = float(np.radians(config.DIRECTION_MIN_DEG))
        msg.angle_increment = float(np.radians(config.DIRECTION_STEP_DEG))
        msg.angle_max = msg.angle_min + msg.angle_increment * (config.N_DIRECTIONS - 1)
        msg.scan_time = 1 / 10.0
        msg.range_min, msg.range_max = float(config.RANGE_MIN_M), float(config.RANGE_MAX_M)
        msg.ranges = ranges.astype(np.float32).tolist()
        msg.intensities = sigma.astype(np.float32).tolist()
        self.publisher.publish(msg)
        self.scans += 1
        if self.scans % 50 == 1:
            self.get_logger().info(f"{self.scans} scans, {self.scanner.pings} pings, "
                                   f"{np.isfinite(ranges).sum()} of 64 directions reported")


def main():
    rclpy.init()
    node = EchoScanNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.try_shutdown()
