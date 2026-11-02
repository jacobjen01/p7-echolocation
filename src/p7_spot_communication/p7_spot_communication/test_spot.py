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

class walkForward(Node):

    def __init__(self):
        super().__init__('walk_forward')
        # 1. Create SDK and Robot object
        sdk = bosdyn.client.create_standard_sdk("EthernetMotionClient")
        robot = sdk.create_robot("10.0.0.3")  # Replace with Spot's IP

        # 2. Authenticate
        robot.authenticate("admin", "4xdse9mz1qut")

        # 3. Time sync and build command client
        robot.time_sync.wait_for_sync()
        command_client = robot.ensure_client(RobotCommandClient.default_service_name)

        # 4. Acquire lease and keep it alive
        lease_client = robot.ensure_client(
            bosdyn.client.lease.LeaseClient.default_service_name
        )
        lease = lease_client.take()
        with bosdyn.client.lease.LeaseKeepAlive(lease_client):
            # 5. Power on motors
            robot.power_on(timeout_sec=20)
            assert robot.is_powered_on(), "Robot power on failed."

            # 6. Stand up command
            stand_cmd = RobotCommandBuilder.synchro_stand_command()
            cmd_id = command_client.robot_command(stand_cmd)

            self.get_logger().info("Standing up")

            time.sleep(3)  # Wait for stand-up to complete

            # 7. Walk forward example (vx, vy, vyaw)
            # walk_cmd = RobotCommandBuilder.synchro_velocity_command(
            #     v_x=0.5, v_y=0.0, v_rot=0.0
            # )
            # command_client.robot_command(walk_cmd)

            self.get_logger().info("Walking")

            # time.sleep(2)

            # 8. Sit down / stop
            sit_cmd = RobotCommandBuilder.synchro_sit_command()
            command_client.robot_command(sit_cmd)
            self.get_logger().info("Sitting down")
            time.sleep(3)

            robot.power_off(cut_immediately=False, timeout_sec=20)
            assert not robot.is_powered_on(), "Robot power off failed."



    # def control_loop(self):
    #     while False:
    #         break




def main(args=None):
    rclpy.init(args=args)
    node = walkForward()
    try:
        rclpy.spin_once(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()