"""Publish Spot's odometry from the Spot SDK robot state.

Publishes:
  /odom        nav_msgs/Odometry   pose of body in odom, twist in body frame
  /tf          odom -> body        (frame names match the p7_description URDF)

Spot has two odometry frames: 'odom' (leg kinematics + IMU) and 'vision'
(also uses the cameras, drifts less). Pick with the 'odom_frame' parameter.
"""

import rclpy
from rclpy.node import Node
from rclpy.time import Time
from geometry_msgs.msg import TransformStamped
from nav_msgs.msg import Odometry
from tf2_ros import TransformBroadcaster

import bosdyn.client
from bosdyn.client.frame_helpers import (
    BODY_FRAME_NAME, ODOM_FRAME_NAME, VISION_FRAME_NAME, get_a_tform_b,
)
from bosdyn.client.robot_state import RobotStateClient


class SpotOdometryPublisher(Node):

    def __init__(self):
        super().__init__('spot_odometry_publisher')

        self.declare_parameter('hostname', '10.0.0.3')
        self.declare_parameter('username', 'admin')
        self.declare_parameter('password', '4xdse9mz1qut')
        self.declare_parameter('rate_hz', 20.0)
        self.declare_parameter('odom_frame', 'odom')   # 'odom' or 'vision'
        self.declare_parameter('body_frame', 'body')   # URDF root frame
        self.declare_parameter('publish_tf', True)

        self.odom_frame = self.get_parameter('odom_frame').value
        if self.odom_frame not in (ODOM_FRAME_NAME, VISION_FRAME_NAME):
            raise ValueError(f"odom_frame must be 'odom' or 'vision', got '{self.odom_frame}'")
        self.body_frame = self.get_parameter('body_frame').value
        self.publish_tf = self.get_parameter('publish_tf').value
        rate = self.get_parameter('rate_hz').value

        # Connect to Spot. Reading robot state needs no lease and no power-on.
        sdk = bosdyn.client.create_standard_sdk('SpotOdometryPublisher')
        self.robot = sdk.create_robot(self.get_parameter('hostname').value)
        self.robot.authenticate(
            self.get_parameter('username').value,
            self.get_parameter('password').value,
        )
        self.robot.time_sync.wait_for_sync()
        self.state_client = self.robot.ensure_client(RobotStateClient.default_service_name)

        self.odom_pub = self.create_publisher(Odometry, 'odom', 10)
        self.tf_broadcaster = TransformBroadcaster(self) if self.publish_tf else None

        self.create_timer(1.0 / rate, self.update)
        self.get_logger().info(
            f'Publishing {self.odom_frame} -> {self.body_frame} odometry at {rate} Hz')

    def robot_to_ros_time(self, robot_ts):
        """Convert a robot-clock protobuf Timestamp to local ROS time."""
        try:
            skew = self.robot.time_sync.get_robot_clock_skew()
            nsec = (robot_ts.seconds * 10**9 + robot_ts.nanos) \
                - (skew.seconds * 10**9 + skew.nanos)
            return Time(nanoseconds=nsec).to_msg()
        except Exception:
            return self.get_clock().now().to_msg()

    def update(self):
        try:
            state = self.state_client.get_robot_state(timeout=0.5)
        except Exception as e:
            self.get_logger().error(f'Failed to get robot state: {e}',
                                    throttle_duration_sec=5.0)
            return

        ks = state.kinematic_state
        odom_T_body = get_a_tform_b(ks.transforms_snapshot, self.odom_frame, BODY_FRAME_NAME)
        if odom_T_body is None:
            self.get_logger().warn('odom -> body transform missing from robot state',
                                   throttle_duration_sec=5.0)
            return

        # Spot reports body velocity in the odom/vision frame; ROS Odometry
        # wants the twist in the child (body) frame, so rotate it.
        vel = (ks.velocity_of_body_in_vision if self.odom_frame == VISION_FRAME_NAME
               else ks.velocity_of_body_in_odom)
        body_R_odom = odom_T_body.rot.inverse()
        lin = body_R_odom.transform_point(vel.linear.x, vel.linear.y, vel.linear.z)
        ang = body_R_odom.transform_point(vel.angular.x, vel.angular.y, vel.angular.z)

        stamp = self.robot_to_ros_time(ks.acquisition_timestamp)
        p, q = odom_T_body.position, odom_T_body.rot

        msg = Odometry()
        msg.header.stamp = stamp
        msg.header.frame_id = self.odom_frame
        msg.child_frame_id = self.body_frame
        msg.pose.pose.position.x = p.x
        msg.pose.pose.position.y = p.y
        msg.pose.pose.position.z = p.z
        msg.pose.pose.orientation.x = q.x
        msg.pose.pose.orientation.y = q.y
        msg.pose.pose.orientation.z = q.z
        msg.pose.pose.orientation.w = q.w
        msg.twist.twist.linear.x, msg.twist.twist.linear.y, msg.twist.twist.linear.z = lin
        msg.twist.twist.angular.x, msg.twist.twist.angular.y, msg.twist.twist.angular.z = ang
        self.odom_pub.publish(msg)

        if self.tf_broadcaster is not None:
            t = TransformStamped()
            t.header = msg.header
            t.child_frame_id = self.body_frame
            t.transform.translation.x = p.x
            t.transform.translation.y = p.y
            t.transform.translation.z = p.z
            t.transform.rotation = msg.pose.pose.orientation
            self.tf_broadcaster.sendTransform(t)


def main(args=None):
    rclpy.init(args=args)
    node = SpotOdometryPublisher()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
