# # Chattet node til at visualisere data under udvikling

# import rclpy
# from rclpy.node import Node

# import numpy as np
# import matplotlib.pyplot as plt
# from scipy.signal import butter, sosfiltfilt

# from p7_interfaces.srv import GetRecording

# class RecordingClient(Node):

#     def __init__(self):
#         super().__init__('recording_client')

#         self.declare_parameter('cutoff', 20000)

#         self.CUTOFF = self.get_parameter('cutoff').value

#         self.client = self.create_client(
#             GetRecording,
#             'get_recording'
#         )

#         while not self.client.wait_for_service(timeout_sec=1.0):
#             self.get_logger().info(
#                 'Waiting for /get_recording service...'
#             )

#         self.get_logger().info('Connected to /get_recording')

#     def get_recording(self):
#         self.get_logger().info("Calling service")
#         request = GetRecording.Request()

#         future = self.client.call_async(request)

#         rclpy.spin_until_future_complete(self, future)

#         if future.result() is None:
#             self.get_logger().error('Service call failed')
#             return None

#         self.get_logger().info("Response received")
#         return future.result().recording.data


# def main(args=None):
#     rclpy.init(args=args)

#     node = RecordingClient()

#     samples = node.get_recording()

#     if samples is not None:
#         samples = np.asarray(samples, dtype=np.int16)

#         node.get_logger().info(
#             f'Received {len(samples)} samples\n {samples}'
#         )

#         # Your microphone sample rate
#         sample_rate = 384000

#         # Højpasfilter
#         sos = butter(
#             4,
#             node.CUTOFF,
#             btype='highpass',
#             fs=sample_rate,
#             output='sos'
#         )

#         filtered = sosfiltfilt(sos, samples)

#         # Time axis in seconds
#         time = np.arange(len(samples)) / sample_rate

#         plt.figure(figsize=(12, 5))

#         plt.plot(time, filtered)

#         plt.xlabel('Time [s]')
#         plt.ylabel('Amplitude')
#         plt.title('AudioMoth Recording')

#         plt.grid(True)
#         plt.tight_layout()

#         plt.show()

#     node.destroy_node()
#     rclpy.shutdown()


# if __name__ == '__main__':
#     main()

import rclpy
from rclpy.node import Node

import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, sosfiltfilt

from p7_interfaces.srv import GetRecording

from scipy.signal import spectrogram



class RecordingClient(Node):

    def __init__(self):
        super().__init__('recording_client')

        self.declare_parameter('cutoff', 20000)

        self.CUTOFF = self.get_parameter('cutoff').value

        self.client = self.create_client(
            GetRecording,
            'get_recording'
        )

        while not self.client.wait_for_service(timeout_sec=1.0):
            self.get_logger().info(
                'Waiting for /get_recording service...'
            )

        self.get_logger().info('Connected to /get_recording')

    def get_recording(self):
        self.get_logger().info("Calling service")

        request = GetRecording.Request()

        future = self.client.call_async(request)

        rclpy.spin_until_future_complete(self, future)

        if future.result() is None:
            self.get_logger().error('Service call failed')
            return None

        self.get_logger().info("Response received")

        return future.result().recording.data


def main(args=None):
    rclpy.init(args=args)

    node = RecordingClient()

    samples = node.get_recording()

    if samples is not None:

        samples = np.asarray(samples, dtype=np.float64)

        node.get_logger().info(
            f'Received {len(samples)} samples'
        )

        # Sample rate
        sample_rate = 384000

        # --------------------------------------------------
        # High-pass filter
        # --------------------------------------------------

        sos = butter(
            4,
            node.CUTOFF,
            btype='highpass',
            fs=sample_rate,
            output='sos'
        )

        filtered = sosfiltfilt(sos, samples)

        # # --------------------------------------------------
        # # FFT
        # # --------------------------------------------------

        # N = len(filtered)

        # # Apply a Hann window to reduce spectral leakage
        # window = np.hanning(N)

        # windowed = filtered * window

        # # Real FFT
        # fft = np.fft.rfft(windowed)

        # # Frequencies corresponding to FFT bins
        # frequencies = np.fft.rfftfreq(
        #     N,
        #     d=1 / sample_rate
        # )

        # # Magnitude
        # magnitude = np.abs(fft)

        # # Normalize
        # magnitude = magnitude / np.sum(window)

        # # Convert to dB
        # magnitude_db = 20 * np.log10(
        #     magnitude + 1e-12
        # )

        # # --------------------------------------------------
        # # Plot
        # # --------------------------------------------------

        # plt.figure(figsize=(12, 6))

        # plt.plot(
        #     frequencies,
        #     magnitude_db
        # )

        # plt.xlabel('Frequency [Hz]')
        # plt.ylabel('Magnitude [dB]')
        # plt.title('Frequency Spectrum')

        # # X-axis from 0 kHz to 190 kHz, every 10 kHz
        # ticks = np.arange(0, 192001, 10000)

        # plt.xticks(
        #     ticks,
        #     ticks // 1000
        # )

        # plt.xlim(
        #     0,# node.CUTOFF,
        #     100000# sample_rate / 2
        # )

        # plt.grid(True)

        # plt.tight_layout()

        # plt.show()

        # Spectrogram
        frequencies, times, Sxx = spectrogram(
            filtered,
            fs=sample_rate,
            window='hann',
            nperseg=4096,
            noverlap=3072
        )

        # Convert to dB
        Sxx_db = 10 * np.log10(Sxx + 1e-12)

        plt.figure(figsize=(12, 6))

        plt.pcolormesh(
            times,
            frequencies / 1000,
            Sxx_db,
            shading='gouraud'
        )

        plt.xlabel('Time [s]')
        plt.ylabel('Frequency [kHz]')
        plt.title('Chirp Spectrogram')

        # Show 0–192 kHz
        plt.ylim(0, 192)

        # Mark every 10 kHz
        plt.yticks(np.arange(0, 193, 10))

        plt.colorbar(label='Power [dB]')

        plt.tight_layout()
        plt.show()


    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
