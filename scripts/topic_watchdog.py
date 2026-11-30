#!/usr/bin/env python3
"""Silent topic watchdog: says nothing while topics publish, warns when one goes quiet.

Usage:
  ./topic_watchdog.py                          # watch the default topics below
  ./topic_watchdog.py /scan /odom              # watch only these
  ./topic_watchdog.py /scan:0.5 /recordings:5  # per-topic timeout in seconds
  ./topic_watchdog.py --timeout 3 --repeat 30  # change defaults

A topic is "silent" if no message has arrived within its timeout (also counted from
startup, so a topic that never publishes is reported too). Each silent topic is warned
about once, then again every --repeat seconds while it stays silent. When it comes
back, one "recovered" line is logged.
"""
import argparse
import time

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy, HistoryPolicy
from rclpy.utilities import remove_ros_args
from rosidl_runtime_py.utilities import get_message

# Topics that should publish continuously while recording. Latched or event-only
# topics (/tf_static, /p7_robot_description, /parameter_events, /rosout) are left
# out because they are silent most of the time even when everything is fine.
DEFAULT_TOPICS = [
    "/scan",
    "/camera/camera/imu",
    "/recordings",
    "/chirp_emitted",
    "/spot/camera/back_fisheye_image/compressed",
    "/odom",
]

# Best effort + volatile is compatible with every publisher QoS (reliable or not,
# latched or not), so the watchdog never misses a topic because of a QoS mismatch.
QOS = QoSProfile(
    history=HistoryPolicy.KEEP_LAST,
    depth=1,
    reliability=ReliabilityPolicy.BEST_EFFORT,
    durability=DurabilityPolicy.VOLATILE,
)


class TopicWatchdog(Node):
    def __init__(self, timeouts, repeat):
        super().__init__("topic_watchdog")
        self.timeouts = timeouts  # topic -> seconds
        self.repeat = repeat
        now = time.monotonic()
        self.last_msg = {t: now for t in timeouts}  # start counting from launch
        self.last_warn = {}  # topic -> time of last warning while silent
        self.subs = {}
        self.check_timer = self.create_timer(0.5, self.check)

    def try_subscribe(self):
        """Subscribe to watched topics as soon as they show up in the graph."""
        types = dict(self.get_topic_names_and_types())
        for topic in self.timeouts:
            if topic in self.subs or topic not in types:
                continue
            try:
                msg_type = get_message(types[topic][0])
            except (AttributeError, ModuleNotFoundError, ValueError) as e:
                self.get_logger().warn(f"{topic}: cannot load type {types[topic][0]} ({e})")
                self.subs[topic] = None  # don't retry every tick
                continue
            # raw=True skips deserialization, so big images cost almost nothing.
            self.subs[topic] = self.create_subscription(
                msg_type, topic, lambda _msg, t=topic: self.on_msg(t), QOS, raw=True
            )

    def on_msg(self, topic):
        self.last_msg[topic] = time.monotonic()
        if topic in self.last_warn:
            del self.last_warn[topic]
            self.get_logger().info(f"{topic} recovered")

    def check(self):
        self.try_subscribe()
        now = time.monotonic()
        for topic, timeout in self.timeouts.items():
            silent_for = now - self.last_msg[topic]
            if silent_for < timeout:
                continue
            last = self.last_warn.get(topic)
            if last is not None and now - last < self.repeat:
                continue
            self.last_warn[topic] = now
            if topic not in self.subs:
                reason = "no publisher found"
            elif self.subs[topic] is None:
                reason = "unknown message type"
            else:
                reason = f"no message for {silent_for:.1f}s"
            self.get_logger().warn(f"{topic}: {reason} (timeout {timeout:g}s)")


def parse_args(argv):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("topics", nargs="*", help="topic or topic:timeout (default: built-in list)")
    p.add_argument("--timeout", type=float, default=2.0, help="default timeout in seconds (default 2)")
    p.add_argument("--repeat", type=float, default=10.0,
                   help="re-warn every N seconds while a topic stays silent (default 10)")
    args = p.parse_args(argv)

    timeouts = {}
    for entry in args.topics or DEFAULT_TOPICS:
        topic, _, t = entry.partition(":")
        timeouts[topic] = float(t) if t else args.timeout
    return timeouts, args.repeat


def main():
    rclpy.init()
    timeouts, repeat = parse_args(remove_ros_args()[1:])
    node = TopicWatchdog(timeouts, repeat)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
