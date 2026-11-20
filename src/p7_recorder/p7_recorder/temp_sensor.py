#!/usr/bin/env python3
"""ROS 2 node that reads an SHT31 over I2C and publishes temperature and humidity."""

import time

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import RelativeHumidity, Temperature
from smbus2 import SMBus, i2c_msg

# SHT31 datasheet typical accuracy: +/-0.3 degC, +/-2 %RH
TEMP_VARIANCE = 0.3 ** 2
RH_VARIANCE = 0.02 ** 2  # RelativeHumidity uses a 0.0-1.0 fraction


def crc8(data):
    crc = 0xFF
    for b in data:
        crc ^= b
        for _ in range(8):
            crc = ((crc << 1) ^ 0x31) & 0xFF if crc & 0x80 else (crc << 1) & 0xFF
    return crc


class Sht31Node(Node):
    def __init__(self):
        super().__init__('sht31_node')

        self.declare_parameter('bus', 1)
        self.declare_parameter('address', 0x44)
        self.declare_parameter('rate_hz', 1.0)
        self.declare_parameter('frame_id', 'sht31_link')

        self.bus_num = self.get_parameter('bus').value
        self.addr = self.get_parameter('address').value
        rate = self.get_parameter('rate_hz').value
        self.frame_id = self.get_parameter('frame_id').value

        self.bus = SMBus(self.bus_num)

        self.temp_pub = self.create_publisher(Temperature, 'temperature', 10)
        self.rh_pub = self.create_publisher(RelativeHumidity, 'humidity', 10)

        self.timer = self.create_timer(1.0 / rate, self.tick)
        self.get_logger().info(
            f'SHT31 on /dev/i2c-{self.bus_num} @ 0x{self.addr:02x}, {rate} Hz'
        )

    def read_sht31(self):
        # Single-shot measurement, high repeatability, no clock stretching
        self.bus.i2c_rdwr(i2c_msg.write(self.addr, [0x24, 0x00]))
        time.sleep(0.02)
        msg = i2c_msg.read(self.addr, 6)
        self.bus.i2c_rdwr(msg)
        d = list(msg)

        if crc8(d[0:2]) != d[2] or crc8(d[3:5]) != d[5]:
            raise OSError('CRC mismatch')

        t_raw = d[0] << 8 | d[1]
        rh_raw = d[3] << 8 | d[4]
        temp_c = -45 + 175 * t_raw / 65535
        rh_pct = 100 * rh_raw / 65535
        return temp_c, rh_pct

    def tick(self):
        try:
            temp_c, rh_pct = self.read_sht31()
        except OSError as e:
            self.get_logger().warn(f'Read error: {e}', throttle_duration_sec=5.0)
            return

        stamp = self.get_clock().now().to_msg()

        t = Temperature()
        t.header.stamp = stamp
        t.header.frame_id = self.frame_id
        t.temperature = temp_c
        t.variance = TEMP_VARIANCE
        self.temp_pub.publish(t)

        h = RelativeHumidity()
        h.header.stamp = stamp
        h.header.frame_id = self.frame_id
        h.relative_humidity = rh_pct / 100.0
        h.variance = RH_VARIANCE
        self.rh_pub.publish(h)

    def destroy_node(self):
        self.bus.close()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = Sht31Node()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()