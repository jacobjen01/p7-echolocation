import time

import rclpy
from rclpy.node import Node
import bosdyn.client
import bosdyn.client.self.lease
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

        #Watchdog timer to ensure we send 0 command if we do not receive something for a while
        self.watchdog_timeout_sec = 0.5
        self.watchdog_timer = self.create_timer(self.watchdog_timeout_sec, self.watchdog_callback)

    def velocity_callback(self, msg: Twist):
        #Reset watchdog timer
        self.watchdog_timer.reset()

        #Parse data
        v_x = msg.linear.x
        v_y = msg.linear.y
        v_rot = msg.angular.z

        self.get_logger().info(f'Cmd vel: vx={v_x:.2f}, vy={v_y:.2f}, v_rot={v_rot:.2f}')
        
        try:
            #build command
            walk_cmd = self.RobotCommandBuilder.synchro_velocity_command(v_x=v_x, v_y=v_y, v_rot=v_rot)

            #send command
            self.command_client.robot_command(walk_cmd)

        except Exception as e:
            self.get_logger().error(f'Failed to send vel cmd: {e}')
    

    def watchdog_callback(self):
        """Triggers KUN hvis der IKKE er modtaget en besked i 500 ms."""
        self.get_logger().warn("Watchdog timeout! No cmd_vel received for 500ms. Stopping robot.")
        
        # Send en STOP-kommando (alle hastigheder er 0.0)
        self.send_velocity(0.0, 0.0, 0.0)
        
        # Stop timeren så den ikke bliver ved med at advare i terminalen, 
        # indtil en ny besked eventuelt vækker den i velocity_callback (via reset)
        # self.watchdog_timer.cancel()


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