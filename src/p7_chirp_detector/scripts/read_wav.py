import scipy
from scipy.io import wavfile
from scipy.signal import welch
from scipy.signal import butter, sosfilt, correlate
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams["agg.path.chunksize"] = 10000   # Set the chunk size for plotting to avoid performance issues with large datasets.

# Convert the wav file to a numpy array using scipy.io.wavfile.read function.

ping_start = 1.3095   # Start time of the ping in seconds
ping_end = 1.3145     # End time of the ping in seconds
pre = 0.005           # Pre-ping duration in seconds
post = 0.040          # Post-ping duration in seconds

def read_wav_file(file_path):
    """
    Function to read a wav file and return the sample rate and audio data.
    Args:
        file_path (str) The path to the wav file.
    Returns:
        tuple: A tuple containing the sample rate and the audio data.
    """
    sample_rate, audio_data = wavfile.read(file_path)
    return sample_rate, audio_data


def plot_time_and_spectrum(audio_data, sample_rate, seconds=3, npersegment=8192):
    """ 
    Function to plot the audio data in the time domain and its spectrum in the frequency domain.
    Args:
        audio_data (numpy array): The audio data.
        sample_rate (int): The sample rate of the audio data.
        seconds (int): The number of seconds of audio to plot. Default is 3.
        npersegment (int): The number of samples per segment for the FFT. Default is 8192.
    """
    number_of_samples = int(seconds * sample_rate)  # seconds of audio
    segment = audio_data[:number_of_samples]
    time = np.arange(len(segment)) / sample_rate
    f, power = welch(audio_data, fs=sample_rate, nperseg=npersegment)   # Welch's method to estimate power spectral density
    # Convert to dB scale
    power_db = 10 * np.log10(power)
    # Convert to kHz
    freq_khz = f / 1000.0
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8))
    ax1.plot(time, segment)
    ax1.set_title("Audio Data in Time Domain")
    ax1.set_xlabel("Time [s]")
    ax1.set_ylabel("Amplitude")
    ax1.grid()
    ax2.plot(freq_khz, power_db)
    ax2.set_title("Audio Spectrum in Frequency Domain")
    ax2.set_xlabel("Frequency [kHz]")
    ax2.set_ylabel("Power [dB]")
    ax2.grid()
    plt.tight_layout()
    plt.show()


def plot_matched_filter_output(matched_output, sample_rate):
    """
    Function to plot the output of the matched filter.
    Args:
        matched_output (numpy array): The output of the matched filter.
        sample_rate (int): The sample rate of the audio data.
    """
    time = np.arange(len(matched_output)) / sample_rate
    plt.figure(figsize=(10, 4))
    plt.plot(time, matched_output)
    plt.title("Matched Filter Output")
    plt.xlabel("Time [s]")
    plt.ylabel("Amplitude")
    plt.grid()
    plt.tight_layout()
    plt.show()


def plot_two_signals(signal1, signal2, sample_rate, title1="Signal 1", title2="Signal 2"):
    """
    Function to plot two signals in the time domain.
    Args:
        signal1 (numpy array): The first signal.
        signal2 (numpy array): The second signal.
        sample_rate (int): The sample rate of the audio data.
        title1 (str): The title for the first signal plot. Default is "Signal 1".
        title2 (str): The title for the second signal plot. Default is "Signal 2".
    """
    time1 = np.arange(len(signal1)) / sample_rate
    time2 = np.arange(len(signal2)) / sample_rate
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8))
    ax1.plot(time1, signal1)
    ax1.set_title(title1)
    ax1.set_xlabel("Time [s]")
    ax1.set_ylabel("Envelope [dB]")
    ax1.grid()
    ax2.plot(time2, signal2)
    ax2.set_title(title2)
    ax2.set_xlabel("Time [s]")
    ax2.set_ylabel("Envelope [dB]")
    ax2.grid()
    plt.tight_layout()
    plt.show()


def compute_spectrum(audio_data, sample_rate, npersegment=8192):
    """
    Function to compute the spectrum of the audio data.
    Args:
        audio_data (numpy array): The audio data.
        sample_rate (int): The sample rate of the audio data.
        npersegment (int): The number of samples per segment for the FFT.
    """
    f, power = welch(audio_data, fs=sample_rate, nperseg=npersegment)   # Welch's method to estimate power spectral density
    # Convert to dB scale
    power_db = 10 * np.log10(power)
    # Convert to kHz
    freq_khz = f / 1000.0
    return freq_khz, power_db


def extract_audio_segment(audio_data, sample_rate, start_time, end_time):
    """
    Function to extract a segment of audio data between start_time and end_time.
    Args:
        audio_data (numpy array): The audio data.
        sample_rate (int): The sample rate of the audio data.
        start_time (float): The start time in seconds.
        end_time (float): The end time in seconds.
        order (int): The order of the filter. Default is 4.
    Returns:
        numpy array: The extracted audio segment.
    """ 
    start_sample = int(start_time * sample_rate)
    end_sample = int(end_time * sample_rate)
    return audio_data[start_sample:end_sample]


def band_pass_filter(audio_data, sample_rate, lowcut, highcut, order=4):
    """
    Function to apply a band-pass filter to the audio data.
    Args:
        audio_data (numpy array): The audio data.
        sample_rate (int): The sample rate of the audio data.
        lowcut (float): The low cut-off frequency in Hz.
        highcut (float): The high cut-off frequency in Hz.
        order (int): The order of the filter. Default is 4.
    Returns:
        numpy array: The filtered audio data.
    """
    audio_data = audio_data.astype(np.float64)
    nyquist = 0.5 * sample_rate
    low = lowcut / nyquist    # Normalize the low cut-off frequency
    high = highcut / nyquist
    sos = butter(order, [low, high], btype='bandpass', output='sos')
    filtered_audio = sosfilt(sos, audio_data)   # Apply the filter to the audio data only forward
    return filtered_audio


def matched_filter(signal, template):
    """
    Function to apply a matched filter to the signal using the template.
    Args:
        signal (numpy array): The input signal.
        template (numpy array): The template to match.
    Returns:
        numpy array: The output of the matched filter.
    """
    return scipy.signal.correlate(signal, template, mode='valid', method='fft')


def envelope(signal):
    """
    Function to compute the envelope of a signal using the Hilbert transform.
    Hilbert transform shifts the  phase of the  signal by 90 degrees,
    creating an analytic signal from which the envelope can be derived using the magnitude.
    Args:
        signal (numpy array): The input signal.
    Returns:
        numpy array: The envelope of the signal.
    """
    analytic_signal = scipy.signal.hilbert(signal)
    return np.abs(analytic_signal)


def envelope_in_dB(signal):
    """
    Function to compute the envelope of a signal in dB using the Hilbert transform.
    Args:
        signal (numpy array): The input signal.
    Returns:
        numpy array: The envelope of the signal in dB.
    """
    signal = signal.astype(np.float64)  # Ensure the signal is in float format
    max_value = np.max(np.abs(signal))
    normalized_signal = signal / max_value 
    analytic_signal = scipy.signal.hilbert(normalized_signal)
    envelope = np.abs(analytic_signal)
    return 20 * np.log10(envelope + 1e-12)  # Adding a small value to avoid log(0)




if __name__ == "__main__":
    file_path = "recordings/data/quiet_1s.wav"

    sample_rate, audio_data = read_wav_file(file_path)
    audio_segment = extract_audio_segment(audio_data, sample_rate, start_time=0, end_time=3)
    filtered_audio = band_pass_filter(audio_data, sample_rate, lowcut=20000, highcut=70000, order=4)
    template = extract_audio_segment(filtered_audio, sample_rate, ping_start, ping_end)

    plot_time_and_spectrum(audio_data, sample_rate, seconds=3, npersegment=8192)
    plot_time_and_spectrum(filtered_audio, sample_rate, seconds=3, npersegment=8192)
    plot_time_and_spectrum(template, sample_rate, seconds=3, npersegment=512)
    # np.save("src/p7_chirp_detector/templates/template.npy", template)
    matched_output = matched_filter(audio_segment, template)
    plot_matched_filter_output(matched_output, sample_rate)

    envelop_output = envelope(matched_output)
    envelop_output_db = envelope_in_dB(matched_output)
    plot_two_signals(envelop_output, envelop_output_db, sample_rate, title1="Envelope of Matched Filter Output", title2="Envelope of Matched Filter Output [dB]")




    



    


