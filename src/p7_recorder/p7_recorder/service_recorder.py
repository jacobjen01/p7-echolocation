import rclpy
from rclpy.node import Node
import numpy as np
from rclpy.parameter import Parameter
from rclpy.exceptions import ParameterUninitializedException
import Jetson.GPIO as GPIO
import time

from p7_audio_helpers.mic_stream import MicStream
from p7_interfaces.msg import MicRecording
from p7_interfaces.srv import GetRecording

class ServiceRecorder(Node):
    def __init__(self):
        super().__init__('recorder')

        # Service server sat op med custom srv GetRecording.srv
        self.record_srv = self.create_service(GetRecording, 'get_recording',self.service_callback)

        # Parameter declaration
        self.declare_parameter('sample_rate', 384000)
        self.declare_parameter('block_size', 4096)
        self.declare_parameter('deque_size', 40)

        # Parametre til sounddevice
        self.SAMPLE_RATE = self.get_parameter('sample_rate').value
        self.BLOCK_SIZE = self.get_parameter('block_size').value
        self.DEQUE_SIZE = self.get_parameter('deque_size').value

        # Declaration for mics using yaml config
        self.declare_parameter('mic_ids', Parameter.Type.STRING_ARRAY)
        try:
            mic_ids = self.get_parameter('mic_ids').value
        except ParameterUninitializedException:
            self.get_logger().fatal(
                "Parameter 'mic_ids' not set. Start with 'ros2 launch p7_interfaces launch_mics.launch.py' "
                "or 'ros2 run p7_recorder recorder --ros-args --params-file "
                "$(ros2 pkg prefix p7_recorder)/share/p7_recorder/config/mics.yaml'")
            raise

        self.mic_configs = []
        for mic_id in mic_ids:
            self.declare_parameter(f'mics.{mic_id}.serial', Parameter.Type.STRING)
            self.declare_parameter(f'mics.{mic_id}.position', Parameter.Type.DOUBLE_ARRAY)
            self.mic_configs.append({
                'id': mic_id,
                'serial': self.get_parameter(f'mics.{mic_id}.serial').value,
                'position': self.get_parameter(f'mics.{mic_id}.position').value,
            })

        # Creating mic objects
        self.mics = []
        for cfg in self.mic_configs:
            mic = MicStream(
                cfg['id'],
                cfg['serial'],
                self.SAMPLE_RATE,
                self.BLOCK_SIZE,
                self.DEQUE_SIZE,
                self.get_logger(),
            )
            mic.logger.info(f'Mic {mic.mic_id} with serial {mic.serial} started')
            self.mics.append(mic)

        for mic in self.mics:
            mic.start()

        # Antal samples vi vil tage henholdsvis før og efter triggeret rammer og chirp emittes. Første tal er antal millisekunder
        self.pre_samples = int(0.000 * self.SAMPLE_RATE)
        self.post_samples = int(0.075 * self.SAMPLE_RATE)

        #GPIO setup
        GPIO.setmode(GPIO.BOARD)
        self.PIN = 33
        GPIO.setup(self.PIN, GPIO.OUT, initial=GPIO.LOW)

        self.get_logger().info("Audiomoth recorder ready")

    def service_callback(self, request, response):
        self.get_logger().info("Service called")

        # Sample index immediately before triggering the chirp
        trigger_samples = []
        for mic in self.mics:
            trigger_samples.append(mic.sample_counter)

        # Trigger external chirp
        # if self.PLAY_SOUND:
        if request.play_sound:
            GPIO.output(self.PIN, GPIO.HIGH)
            time.sleep(0.001)
            GPIO.output(self.PIN, GPIO.LOW)

        # --------------------------------------------------
        # WAIT UNTIL WE HAVE ENOUGH AUDIO AFTER THE TRIGGER
        # --------------------------------------------------

        target_samples = [t + self.post_samples for t in trigger_samples]

        timeout = 1.0
        start_time = time.monotonic()
 
        while not all(
            mic.sample_counter >= target
            for mic, target in zip(self.mics, target_samples)
        ):
            if time.monotonic() - start_time > timeout:
                late = [
                    mic.mic_id
                    for mic, target in zip(self.mics, target_samples)
                    if mic.sample_counter < target
                ]
                self.get_logger().error(
                    f'Timed out waiting for post-trigger samples from: {", ".join(late)}'
                )
                break

            time.sleep(0.001)


        # --------------------------------------------------
        # Copy current buffer
        # --------------------------------------------------

        recordings = []
        for mic, trigger in zip(self.mics, trigger_samples):
            recording = mic.get_window(trigger, self.pre_samples, self.post_samples)
            recordings.append(recording)
 
            if recording.size == 0:
                mic.logger.warn('Empty recording')
                continue
 
            # int32 so abs(-32768) doesn't overflow int16
            # as_int = recording.astype(np.int32)
            # mic.logger.info(
            #     f'{recording.size} samples '
            #     f'({recording.size / self.SAMPLE_RATE * 1000:.2f} ms), '
            #     f'peak {np.max(np.abs(as_int))}, '
            #     f'RMS {np.sqrt(np.mean(as_int.astype(float) ** 2)):.2f}'
            # )
 
        # TODO step 16: return all mics once GetRecording has MicRecording[] recordings.
        # Until then, return the first mic so the existing client keeps working.
        for mic, recording in zip(self.mics, recordings):
            msg = MicRecording()
            msg.mic_id = mic.mic_id
            msg.serial = mic.serial
            msg.data = recording
            response.recordings.append(msg)
 
        return response


    def destroy_node(self):
        for mic in self.mics:
            mic.close()
        GPIO.cleanup()
        super().destroy_node()

def main(args=None):
    rclpy.init(args=args)
    try:
        node = ServiceRecorder()
    except ParameterUninitializedException:
        rclpy.shutdown()
        return 1
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()