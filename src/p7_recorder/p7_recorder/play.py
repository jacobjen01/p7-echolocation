import rclpy
from rclpy.node import Node
from std_msgs.msg import Int16MultiArray
import sounddevice as sd
import numpy as np
from collections import deque

from p7_interfaces.srv import GetRecording

import Jetson.GPIO as GPIO
import time

class Player(Node):
    def __init__(self):
        super().__init__('player')

        GPIO.setmode(GPIO.BOARD)

        self.PIN = 33

        GPIO.setup(self.PIN, GPIO.OUT, initial=GPIO.LOW)

        self.timer = self.create_timer(1, self.service_callback)

    def service_callback(self):
        self.get_logger().info("playing")

        GPIO.output(self.PIN, GPIO.HIGH)
        time.sleep(0.001)
        GPIO.output(self.PIN, GPIO.LOW)

    def destroy_node(self):
        super().destroy_node()

def main(args=None):
    rclpy.init(args=args)
    node = Player()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()