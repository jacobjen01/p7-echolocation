import rclpy
from rclpy.node import Node
from std_msgs.msg import Int16MultiArray
import sounddevice as sd
import numpy as np

# from p7_interfaces.srv import GetRecording


class PublishingRecorder(Node):
    def __init__(self):
        super().__init__('recorder')

        self.record_pub = self.create_publisher(Int16MultiArray, 'recording', 10)
        # self.record_srv = self.create_service(GetRecording, 'get_recording',self.service_callback)

        self.SAMPLE_RATE = 384000
        self.CHANNELS = 1
        self.BLOCK_SIZE = 4096

        self.stream = sd.InputStream(
            samplerate=self.SAMPLE_RATE,
            channels=self.CHANNELS,
            dtype="int16",
            blocksize=self.BLOCK_SIZE,
            device="hw:0,0",
            callback=self.audio_callback,
        )
        self.stream.start()
        self.get_logger().info("Streaming AudioMoth...")

    def audio_callback(self, indata, frames, time, status):
        """Called by sounddevice on its own audio thread for every block."""
        if status:
            self.get_logger().warn(str(status))

        samples = indata[:, 0].copy()

        self.get_logger().debug(
            f"samples={samples.shape}, dtype={samples.dtype}, "
            f"min={samples.min()}, max={samples.max()}"
        )

        msg = Int16MultiArray()
        msg.data = samples.tolist()
        self.record_pub.publish(msg)

    def destroy_node(self):
        self.stream.stop()
        self.stream.close()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = PublishingRecorder()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()