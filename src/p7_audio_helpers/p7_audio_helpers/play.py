import rclpy
from rclpy.node import Node
from std_msgs.msg import Int16MultiArray
import sounddevice as sd
import numpy as np
from collections import deque

from p7_interfaces.srv import GetRecording

import Jetson.GPIO as GPIO
import time
from std_msgs.msg import Header

class Player(Node):
    def __init__(self):
        super().__init__('player')

        GPIO.setmode(GPIO.BOARD)

        self.PIN = 33

        self.pub = self.create_publisher(Header, 'chirp_emitted', 10)

        GPIO.setup(self.PIN, GPIO.OUT, initial=GPIO.LOW)

        self.timer = self.create_timer(0.1, self.service_callback)

    def service_callback(self):
        # self.get_logger().info("playing")


        msg = Header()
        msg.stamp = self.get_clock().now().to_msg()
        msg.frame_id = 'skibidi_frame'
        
        self.pub.publish(msg)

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