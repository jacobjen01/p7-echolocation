#ROS 2 node: /recordings (p7_cpp_recorder) -> /echo_scan (sensor_msgs/LaserScan) in frame mic_array.
#64 beams from -180 deg in 5.625 deg steps, range inf = nothing or unsure, intensities = sigma (m, uncertainty).
#Each timer tick handles every new chirp for the sync, but only the newest one gets a scan: if the CPU is slower
#than the chirps, pings are skipped instead of falling behind.
import os

import numpy as np
import rclpy
from echo_core import config
from p7_interfaces.msg import MicRecordings
from rclpy.node import Node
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
        self.get_logger().info(f"model {os.path.abspath(model_dir)}, {threads} threads")
        self.create_subscription(MicRecordings, "recordings", self.on_audio, 100)  #~1 s of blocks while a scan runs
        self.create_subscription(Temperature, "temperature", self.on_temperature, 10)
        self.publisher = self.create_publisher(LaserScan, "echo_scan", 10)
        self.create_timer(0.05, self.on_timer)
        self.scans = 0

    def on_audio(self, msg):
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        self.scanner.add([r.first_sample for r in msg.recordings], [r.data for r in msg.recordings], stamp)

    def on_temperature(self, msg):
        self.temperature_c = msg.temperature

    def on_timer(self):
        newest = None
        while (chirp := self.scanner.next_chirp()) is not None:
            ping, direct = self.scanner.sync(chirp)
            newest = (chirp, ping, direct)
        if newest is None or newest[2] is None:
            return  #no new ping, or still warming up (first per-mic templates)
        chirp, ping, direct = newest
        ranges, sigma = self.scanner.scan(ping, direct, self.temperature_c)
        msg = LaserScan()
        t = self.scanner.chirp_time(chirp)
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
