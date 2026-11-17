#Spot's own leg odometry -> ROS: TF odom -> body and nav_msgs/Odometry on /odom, at ~20 Hz.
#Read only: no lease, no power, the robot is never commanded. Login from the environment, not the code:
#  SPOT_USER=... SPOT_PASSWORD=... ros2 run p7_spot_communication spot_odometry [--ros-args -p spot_ip:=10.0.0.3]
import os

import bosdyn.client
import rclpy
from bosdyn.client.frame_helpers import BODY_FRAME_NAME, ODOM_FRAME_NAME, get_a_tform_b
from bosdyn.client.robot_state import RobotStateClient
from geometry_msgs.msg import TransformStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from tf2_ros import TransformBroadcaster


class SpotOdometry(Node):

    def __init__(self):
        super().__init__('spot_odometry')
        ip = self.declare_parameter('spot_ip', '10.0.0.3').value
        self.odom_frame = self.declare_parameter('odom_frame', 'odom').value
        self.body_frame = self.declare_parameter('body_frame', 'body').value  #the URDF hangs the box off 'body'
        robot = bosdyn.client.create_standard_sdk('P7Odometry').create_robot(ip)
        robot.authenticate(os.environ['SPOT_USER'], os.environ['SPOT_PASSWORD'])
        robot.time_sync.wait_for_sync()
        self.to_local = robot.time_sync.get_robot_time_converter()  #robot clock -> this computer's clock
        self.state_client = robot.ensure_client(RobotStateClient.default_service_name)
        self.tf = TransformBroadcaster(self)
        self.publisher = self.create_publisher(Odometry, 'odom', 10)
        self.create_timer(0.05, self.update)
        self.get_logger().info(f'Spot {ip}: publishing {self.odom_frame} -> {self.body_frame}')

    def update(self):
        try:
            state = self.state_client.get_robot_state().kinematic_state
        except bosdyn.client.Error as e:  #e.g. 'No internal robot state' while Spot is still booting
            self.get_logger().warn(f'no robot state from Spot: {e}', throttle_duration_sec=5.0)
            return
        pose = get_a_tform_b(state.transforms_snapshot, ODOM_FRAME_NAME, BODY_FRAME_NAME)
        t = self.to_local.local_seconds_from_robot_timestamp(state.acquisition_timestamp)
        stamp = rclpy.time.Time(seconds=t).to_msg()

        tf = TransformStamped()
        tf.header.stamp, tf.header.frame_id, tf.child_frame_id = stamp, self.odom_frame, self.body_frame
        tf.transform.translation.x, tf.transform.translation.y, tf.transform.translation.z = pose.x, pose.y, pose.z
        r = tf.transform.rotation
        r.x, r.y, r.z, r.w = pose.rot.x, pose.rot.y, pose.rot.z, pose.rot.w
        self.tf.sendTransform(tf)

        msg = Odometry()
        msg.header, msg.child_frame_id = tf.header, self.body_frame
        msg.pose.pose.position.x, msg.pose.pose.position.y, msg.pose.pose.position.z = pose.x, pose.y, pose.z
        msg.pose.pose.orientation = tf.transform.rotation  #twist left empty: nothing uses it yet
        self.publisher.publish(msg)


def main():
    rclpy.init()
    node = SpotOdometry()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.try_shutdown()
