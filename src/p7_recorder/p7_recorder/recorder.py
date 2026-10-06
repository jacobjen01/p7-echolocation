import rclpy
from rclpy.node import Node
from std_msgs.msg import Int16MultiArray
import sounddevice as sd
import numpy as np
from collections import deque

from p7_interfaces.srv import GetRecording

import Jetson.GPIO as GPIO
import time

class Recorder(Node):
    def __init__(self):
        super().__init__('recorder')

        # Service server sat op med custom srv GetRecording.srv
        self.record_srv = self.create_service(GetRecording, 'get_recording',self.service_callback)

        self.declare_parameter('sample_rate', 384000)
        self.declare_parameter('channels', 1)
        self.declare_parameter('block_size', 4096) #4096
        self.declare_parameter('device', 'hw:0,0')
        self.declare_parameter('deque_size', 40)

        # Counter til at holde styr på hvor mange samples er optaget. Bruges senere til at udregne et sample index
        self.sample_counter = 0

        # Antal samples vi vil tage henholdsvis før og efter triggeret rammer og chirp emittes. Første tal er antal millisekunder
        self.pre_samples = int(0.002 * 384000)
        self.post_samples = int(0.01 * 384000)


        GPIO.setmode(GPIO.BOARD)

        self.PIN = 33

        GPIO.setup(self.PIN, GPIO.OUT, initial=GPIO.LOW)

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


        start_sample = self.sample_counter
        end_sample = start_sample + len(samples)

        self.latest.append((start_sample, samples))

        self.sample_counter = end_sample
        # Propper data ind i buffer
        # self.latest.append(samples)

    def service_callback(self, request, response):
        # Service callback. Sender bare det senest optagede data tilbage til klienten. Det er lavet sådan da jeg oplevede at der var "huller" i dataet
        # og jeg fandt ud af at det skyldtes at ros og sounddevice skulle slås lidt og vente på hinanden så nu bruger det en buffer kinda
        self.get_logger().info("Service called")

        trigger_sample = self.sample_counter

        GPIO.output(self.PIN, GPIO.HIGH)
        time.sleep(0.001)
        GPIO.output(self.PIN, GPIO.LOW)

        audio = np.concatenate([block for _, block in self.latest])

        first_sample = self.latest[0][0]

        trigger_index = trigger_sample - first_sample

        start = trigger_index - self.pre_samples
        end = trigger_index + self.post_samples

        recording = audio[start:end]

        response.recording.data = recording.tolist()

        # samples = self.latest[-1]

        # response.recording.data = samples.tolist()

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