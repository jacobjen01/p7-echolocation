import rclpy
from rclpy.node import Node
from std_msgs.msg import Int16MultiArray
import sounddevice as sd
import numpy as np
from collections import deque

from p7_interfaces.srv import GetRecording

class Recorder(Node):
    def __init__(self):
        super().__init__('recorder')

        # Service server sat op med custom srv GetRecording.srv
        self.record_srv = self.create_service(GetRecording, 'get_recording',self.service_callback)

        self.declare_parameter('sample_rate', 384000)
        self.declare_parameter('channels', 1)
        self.declare_parameter('block_size', 4096)
        self.declare_parameter('device', 'hw:0,0')
        self.declare_parameter('deque_size', 1)

        # Parametre til sounddevice
        self.SAMPLE_RATE = self.get_parameter('sample_rate').value
        self.CHANNELS = self.get_parameter('channels').value
        self.BLOCK_SIZE = self.get_parameter('block_size').value
        self.DEVICE = self.get_parameter('device').value
        self.DEQUE_SIZE = self.get_parameter('deque_size').value

        # buffer
        self.latest = deque(maxlen=self.DEQUE_SIZE)

        # Lyd stream med sounddevice
        self.stream = sd.InputStream(
            samplerate=self.SAMPLE_RATE,
            channels=self.CHANNELS,
            dtype="int16",
            blocksize=self.BLOCK_SIZE,
            device=self.DEVICE,
            callback=self.audio_callback,
        )
        self.stream.start()
        self.get_logger().info("Audiomoth recorder ready")

    def audio_callback(self, indata, frames, time, status):
        # Callback til lydstream
        if status:
            self.get_logger().warn(str(status))

        # Kopierer data
        samples = indata[:, 0].copy()

        # Propper data ind i buffer
        self.latest.append(samples)

    def service_callback(self, request, response):
        # Service callback. Sender bare det senest optagede data tilbage til klienten. Det er lavet sådan da jeg oplevede at der var "huller" i dataet
        # og jeg fandt ud af at det skyldtes at ros og sounddevice skulle slås lidt og vente på hinanden så nu bruger det en buffer kinda
        samples = self.latest[-1]

        response.recording.data = samples.tolist()

        return response

    def destroy_node(self):
        self.stream.stop()
        self.stream.close()
        super().destroy_node()

def main(args=None):
    rclpy.init(args=args)
    node = Recorder()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()