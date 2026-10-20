import threading
import time

from p7_interfaces.msg import PingTrigger
from p7_interfaces.srv import GetAudio, GetRecording
from p7_recorder.audio_service import chunk_to_msg, handle_get_audio
from p7_recorder.mic_stream import MicStream
import rclpy
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.parameter import Parameter


class MultiRecorder(Node):
    """
    Records all AudioMoths into ring buffers and serves the audio.

    Services:
      get_recording  (GetRecording) fire one ping and return a window around it
                     (snapshot, used by audio_plotter)
      get_audio      (GetAudio) streaming: new audio since the caller's cursor
                     (used by chirp_detector)
    Topic:
      ping/trigger   (PingTrigger) every time the ping timer pulses the speaker
    """

    def __init__(self):
        super().__init__('multi_recorder')

        # Parameter declaration
        self.declare_parameter('sample_rate', 384000)
        self.declare_parameter('block_size', 4096)
        self.declare_parameter('buffer_seconds', 5.0)      # ring buffer length per mic
        self.declare_parameter('max_samples', 38400)       # GetAudio default cap per mic (0.1 s)
        self.declare_parameter('ping_period_s', 0.0)       # > 0: pulse the speaker this often
        self.declare_parameter('gpio_pin', 33)

        # Parametre til sounddevice
        self.SAMPLE_RATE = self.get_parameter('sample_rate').value
        self.BLOCK_SIZE = self.get_parameter('block_size').value
        self.BUFFER_SECONDS = float(self.get_parameter('buffer_seconds').value)
        self.MAX_SAMPLES = int(self.get_parameter('max_samples').value)
        self.PING_PERIOD = float(self.get_parameter('ping_period_s').value)
        self.PIN = int(self.get_parameter('gpio_pin').value)

        # Declaration for mics using yaml config
        self.declare_parameter('mic_ids', Parameter.Type.STRING_ARRAY)
        mic_ids = self.get_parameter('mic_ids').value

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
                self.BUFFER_SECONDS,
                self.get_logger(),
            )
            mic.logger.info(f'Mic {mic.mic_id} with serial {mic.serial} started')
            self.mics.append(mic)

        for mic in self.mics:
            mic.start()

        # Antal samples vi vil tage henholdsvis før og efter triggeret rammer og chirp emittes.
        # Første tal er antal millisekunder
        self.pre_samples = int(0.000 * self.SAMPLE_RATE)
        self.post_samples = int(0.075 * self.SAMPLE_RATE)

        # GPIO is set up on first use, so this file can be imported on a PC
        # without Jetson.GPIO (the replay node shares code with it)
        self._gpio = None
        self._gpio_lock = threading.Lock()

        # Each service gets its own callback group, and main() uses a
        # MultiThreadedExecutor: the snapshot service waits up to ~75 ms for
        # audio, and must not hold up the streaming service meanwhile.
        self.record_srv = self.create_service(
            GetRecording, 'get_recording', self.service_callback,
            callback_group=MutuallyExclusiveCallbackGroup())
        self.audio_srv = self.create_service(
            GetAudio, 'get_audio', self.get_audio_callback,
            callback_group=MutuallyExclusiveCallbackGroup())

        # Periodic ping: pulse the speaker trigger every ping_period_s
        self.trigger_pub = self.create_publisher(PingTrigger, 'ping/trigger', 10)
        self.trigger_count = 0
        if self.PING_PERIOD > 0:
            self._setup_gpio()
            self.ping_timer = self.create_timer(
                self.PING_PERIOD, self.ping_timer_callback,
                callback_group=MutuallyExclusiveCallbackGroup())
            self.get_logger().info(f'Pinging every {self.PING_PERIOD:g} s on GPIO {self.PIN}')

        # Driver problems are counted in the audio callback and logged here
        self._reported = {mic.mic_id: (0, 0) for mic in self.mics}
        self.status_timer = self.create_timer(5.0, self.status_timer_callback)

        self.get_logger().info('Audiomoth recorder ready')

    # ------------------------------------------------------------- GPIO

    def _setup_gpio(self):
        if self._gpio is None:
            import Jetson.GPIO as GPIO
            GPIO.setmode(GPIO.BOARD)
            GPIO.setup(self.PIN, GPIO.OUT, initial=GPIO.LOW)
            self._gpio = GPIO

    def _pulse(self):
        # Trigger external chirp: a 1 ms pulse on the GPIO pin
        with self._gpio_lock:
            self._setup_gpio()
            self._gpio.output(self.PIN, self._gpio.HIGH)
            time.sleep(0.001)
            self._gpio.output(self.PIN, self._gpio.LOW)

    def ping_timer_callback(self):
        msg = PingTrigger()
        msg.mic_ids = [mic.mic_id for mic in self.mics]
        msg.sample_index = [mic.sample_counter for mic in self.mics]
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.trigger_id = self.trigger_count
        self._pulse()
        self.trigger_pub.publish(msg)
        self.trigger_count += 1

    # --------------------------------------------------------- services

    def get_audio_callback(self, request, response):
        # Streaming read: new audio since each cursor, copied out of the ring buffers
        return handle_get_audio(request, response, self.mics, self.MAX_SAMPLES)

    def service_callback(self, request, response):
        self.get_logger().info('Service called')

        # Sample index immediately before triggering the chirp
        trigger_samples = []
        for mic in self.mics:
            trigger_samples.append(mic.sample_counter)

        # Trigger external chirp
        if request.play_sound:
            self._pulse()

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
        # Copy the window out of each ring buffer
        # --------------------------------------------------

        for mic, trigger in zip(self.mics, trigger_samples):
            chunk = mic.get_window_chunk(trigger, self.pre_samples, self.post_samples)
            if chunk.data.size == 0:
                mic.logger.warn('Empty recording')
            response.recordings.append(chunk_to_msg(mic, chunk))

        return response

    def status_timer_callback(self):
        for mic in self.mics:
            counts = (mic.overflows, mic.status_count)
            if counts != self._reported[mic.mic_id]:
                mic.logger.warn(
                    f'{mic.serial}: {counts[0]} input overflow(s), '
                    f'{counts[1]} driver status message(s) so far'
                )
                self._reported[mic.mic_id] = counts

    def destroy_node(self):
        for mic in self.mics:
            mic.close()
        if self._gpio is not None:
            self._gpio.cleanup()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = MultiRecorder()
    executor = MultiThreadedExecutor()
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
