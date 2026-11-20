import time

import rclpy
from rclpy.node import Node
import bosdyn.client
import bosdyn.client.lease
import bosdyn.client.power
from bosdyn.client.robot_command import (
    RobotCommandBuilder,
    RobotCommandClient,
)

from geometry_msgs.msg import Twist

class spotCommandForwarder(Node):

    def __init__(self):
        super().__init__('spot_command_forwarder')
        # 1. Create SDK and Robot object
        self.sdk = bosdyn.client.create_standard_sdk("EthernetMotionClient")
        self.robot = self.sdk.create_robot("10.0.0.3")

        # 2. Authenticate
        self.robot.authenticate("admin", "4xdse9mz1qut")

        # 3. Time sync and build command client
        self.robot.time_sync.wait_for_sync()
        self.command_client = self.robot.ensure_client(RobotCommandClient.default_service_name)

        # 4. Acquire self.lease and keep it alive
        self.lease_client = self.robot.ensure_client(
            bosdyn.client.lease.LeaseClient.default_service_name
        )
        self.lease = self.lease_client.take()

        self.lease_keep_alive = bosdyn.client.lease.LeaseKeepAlive(self.lease_client, must_acquire=True, return_at_exit=True)

        # 5. Power on and stand up once during init
        self.get_logger().info("Powering on and standing up")
        self.robot.power_on(timeout_sec=20)

        stand_cmd = RobotCommandBuilder.synchro_stand_command()
        self.command_client.robot_command(stand_cmd)


        # 6. Creating subscription to velocity command
        self.create_subscription(Twist, 'cmd_vel', self.velocity_callback, 10)
        self.get_logger().info("Ready and listening to cmd_vel topic")
        self.velocity_command_duration = 0.1


        #Watchdog timer to ensure we send 0 command if we do not receive something for a while
        self.watchdog_timeout_sec = 0.1
        self.watchdog_timer = self.create_timer(self.watchdog_timeout_sec, self.watchdog_callback)
        
        self.is_moving = False

    def velocity_callback(self, msg: Twist):
        #Reset watchdog timer
        self.watchdog_timer.reset()
        self.is_moving = True

        #Parse data
        v_x = msg.linear.x
        v_y = msg.linear.y
        v_rot = msg.angular.z

        self.get_logger().info(f'Cmd vel: vx={v_x:.2f}, vy={v_y:.2f}, v_rot={v_rot:.2f}')
        
        try:
            #build command
            walk_cmd = RobotCommandBuilder.synchro_velocity_command(v_x=v_x, v_y=v_y, v_rot=v_rot)

            #send command
            self.command_client.robot_command(walk_cmd, end_time_secs=time.time() + self.velocity_command_duration)

        except Exception as e:
            self.get_logger().error(f'Failed to send vel cmd: {e}')
    

    def watchdog_callback(self):
        """Fires only if no cmd_vel message arrived within the timeout."""
        if not self.is_moving:
            self.get_logger().info("Already not moving")
            return

        self.get_logger().warn(f"Watchdog timeout! No cmd_vel for {self.watchdog_timeout_sec * 1000} ms. Stopping robot.", throttle_duration_sec=5.0)
        try:
            stand_cmd = RobotCommandBuilder.synchro_stand_command()
            self.command_client.robot_command(stand_cmd)
            # stop_cmd = RobotCommandBuilder.synchro_velocity_command(v_x=0.0, v_y=0.0, v_rot=0.0)
            # self.command_client.robot_command(stop_cmd, end_time_secs=time.time() + self.velocity_command_duration)
            self.is_moving = False
        except Exception as e:
            self.get_logger().error(f'Failed to send stop cmd: {e}')


    def cleanup(self):
        self.get_logger().info("Shutting down... Sitting and powering off.")

        try:
            #sit
            sit_cmd = RobotCommandBuilder.synchro_sit_command()
            self.command_client.robot_command(sit_cmd)

            #Power off mottors
            self.robot.power_off(cut_immediately=False, timeout_sec=20)
            
        except Exception as e:
            self.get_logger().error(f"Error during cleanup: {e}")

        finally:
            if hasattr(self, 'lease_keep_alive'):
                self.lease_keep_alive.shutdown()



def main(args=None):
    rclpy.init(args=args)
    node = spotCommandForwarder()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.cleanup()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()