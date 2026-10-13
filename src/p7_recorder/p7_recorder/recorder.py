import rclpy
from rclpy.node import Node
from std_msgs.msg import Int16MultiArray
import sounddevice as sd
import numpy as np
from collections import deque

from p7_interfaces.srv import GetRecording

import Jetson.GPIO as GPIO
import time

import subprocess
import re

class Recorder(Node):
    def __init__(self):
        super().__init__('recorder')

        # Service server sat op med custom srv GetRecording.srv
        self.record_srv = self.create_service(GetRecording, 'get_recording',self.service_callback)

        # Parameter declaration
        self.declare_parameter('sample_rate', 384000)
        self.declare_parameter('channels', 1)
        self.declare_parameter('block_size', 4096) #4096
        # self.declare_parameter('device', 'hw:0,0')
        self.declare_parameter('deque_size', 40)
        # self.declare_parameter('play_sound', True)
        self.declare_parameter('microphone_serial', '0384_24AE4B0168646C35')

        # Parametre til sounddevice
        self.SAMPLE_RATE = self.get_parameter('sample_rate').value
        self.CHANNELS = self.get_parameter('channels').value
        self.BLOCK_SIZE = self.get_parameter('block_size').value
        # self.DEVICE = self.get_parameter('device').value
        self.DEQUE_SIZE = self.get_parameter('deque_size').value
        # self.PLAY_SOUND = self.get_parameter('play_sound').value

        self.MICROPHONE_SERIAL = self.get_parameter('microphone_serial').value

        if not self.MICROPHONE_SERIAL:
            raise RuntimeError(
                "microphone_serial parameter must be specified"
            )

        self.DEVICE = self.find_audiomoth_device(self.MICROPHONE_SERIAL)

        # Counter til at holde styr på hvor mange samples er optaget. Bruges senere til at udregne et sample index
        self.sample_counter = 0

        # Antal samples vi vil tage henholdsvis før og efter triggeret rammer og chirp emittes. Første tal er antal millisekunder
        self.pre_samples = int(0.000 * 384000)
        self.post_samples = int(0.075 * 384000)

        #GPIO setup
        GPIO.setmode(GPIO.BOARD)
        self.PIN = 33
        GPIO.setup(self.PIN, GPIO.OUT, initial=GPIO.LOW)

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

    def find_audiomoth_device(self, serial):
        """
        Find the current ALSA device belonging to an AudioMoth
        with the specified USB serial number.
        """

        self.get_logger().info(
            f"Searching for AudioMoth with serial: {serial}"
        )

        # Get USB device information
        result = subprocess.run(
            ["lsusb", "-v", "-d", "16d0:06f3"],
            capture_output=True,
            text=True,
            check=True
        )

        output = result.stdout

        # Find the USB device containing our serial
        if serial not in output:
            raise RuntimeError(
                f"AudioMoth with serial {serial} was not found"
            )

        self.get_logger().info(
            f"Found AudioMoth USB device with serial {serial}"
        )

        # Now ask sounddevice what audio devices are available
        devices = sd.query_devices()

        audiomoth_devices = []

        for i, device in enumerate(devices):

            name = device["name"]

            if (
                "AudioMoth" in name
                and device["max_input_channels"] > 0
            ):
                audiomoth_devices.append((i, device))

        if len(audiomoth_devices) == 0:
            raise RuntimeError(
                "AudioMoth was found on USB, but no AudioMoth "
                "input device was found by sounddevice"
            )

        if len(audiomoth_devices) == 1:
            device_index, device = audiomoth_devices[0]

            self.get_logger().info(
                f"Using AudioMoth device {device_index}: "
                f"{device['name']}"
            )

            return device_index

        # More than one AudioMoth is connected.
        # We need to map USB serial -> ALSA device.
        raise RuntimeError(
            f"Found {len(audiomoth_devices)} AudioMoth audio devices. "
            "Automatic serial-to-ALSA mapping is required."
        )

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
        self.get_logger().info("Service called")

        # Sample index immediately before triggering the chirp
        trigger_sample = self.sample_counter

        # Trigger external chirp
        # if self.PLAY_SOUND:
        if request.play_sound:
            GPIO.output(self.PIN, GPIO.HIGH)
            time.sleep(0.001)
            GPIO.output(self.PIN, GPIO.LOW)

        # --------------------------------------------------
        # WAIT UNTIL WE HAVE ENOUGH AUDIO AFTER THE TRIGGER
        # --------------------------------------------------

        target_sample = trigger_sample + self.post_samples

        timeout = 1.0
        start_time = time.time()

        while self.sample_counter < target_sample:

            if time.time() - start_time > timeout:
                self.get_logger().error(
                    "Timed out waiting for post-trigger samples"
                )
                break

            time.sleep(0.001)

        # --------------------------------------------------
        # Copy current buffer
        # --------------------------------------------------

        audio = np.concatenate(
            [block for _, block in self.latest]
        )

        first_sample = self.latest[0][0]

        trigger_index = trigger_sample - first_sample

        start = trigger_index - self.pre_samples
        end = trigger_index + self.post_samples

        # Check that requested range actually exists
        if start < 0:
            self.get_logger().error(
                f"Not enough pre-trigger data: start={start}"
            )
            start = 0

        if end > len(audio):
            self.get_logger().error(
                f"Not enough post-trigger data: "
                f"requested end={end}, available={len(audio)}"
            )
            end = len(audio)

        recording = audio[start:end]

        self.get_logger().info(
            f"Recording samples: {len(recording)}"
        )

        self.get_logger().info(
            f"Recording duration: "
            f"{len(recording) / self.SAMPLE_RATE * 1000:.2f} ms"
        )

        self.get_logger().info(
            f"Peak amplitude: {np.max(np.abs(recording))}"
        )

        self.get_logger().info(
            f"RMS: {np.sqrt(np.mean(recording.astype(float)**2)):.2f}"
        )

        response.recording.data = recording.tolist()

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