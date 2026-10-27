import scipy
from scipy.io import wavfile
from scipy.signal import welch
from scipy.signal import butter, sosfilt, correlate
import numpy as np
import matplotlib.pyplot as plt
import time

plt.rcParams["agg.path.chunksize"] = 10000   # Set the chunk size for plotting to avoid performance issues with large datasets.
template = np.load("src/p7_chirp_detector/templates/template.npy")

# Convert the wav file to a numpy array using scipy.io.wavfile.read function.

ping_start = 1.3095   # Start time of the ping in seconds
ping_end = 1.3145     # End time of the ping in seconds
pre = 0.005           # Pre-ping duration in seconds
post = 0.040          # Post-ping duration in secondsch  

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


def plot_two_signals(signal1, signal2, sample_rate, title1="Signal 1", title2="Signal 2", threshold=None):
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
    ax1.set_ylabel("Amplitude")
    ax1.grid()
    ax2.plot(time2, signal2)
    ax2.set_title(title2)
    ax2.set_xlabel("Time [s]")
    ax2.set_ylabel("Envelope [dB]")
    ax2.grid()
    if threshold is not None:
        ax2.axhline(y=threshold, color='r', linestyle='--', label=f'Threshold: {threshold:.2f} dB')
        ax2.legend()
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


def design_bandpass(sample_rate, low_hz, high_hz, order=4):
    """
    Design a digital Butterworth band-pass filter.
    Args:
        sample_rate (int): The sample rate of the audio data.
        low_hz (float): The low cut-off frequency in Hz.
        high_hz (float): The high cut-off frequency in Hz.
        order (int): The order of the filter. Default is 4.
    Returns:
        sos (numpy array): Second-Order Sections. Numerical coefficients that describe how the filter should behave.
    """
    nyquist = 0.5 * sample_rate
    low = low_hz / nyquist    # Normalize the low cut-off frequency
    high = high_hz / nyquist
    sos = butter(order, [low, high], btype='bandpass', output='sos')
    return sos


def apply_bandpass(sos, audio_data, zi=None):
    """
    Apply an SOS band-pass filter to audio data.

    Args:
        sos (numpy.ndarray): SOS filter coefficients.
        audio_data (numpy.ndarray): Input mono audio samples.
        zi (numpy.ndarray or None): Initial filter state.
            If None, start with zero-valued states.

    Returns:
        filtered_audio (numpy.ndarray): Filtered audio samples.
        zf (numpy.ndarray): Final filter state, reusable
                            as zi for the next audio chunk.
    """
    audio_data = np.asarray(audio_data, dtype=np.float64)

    # Initialize the filter state for the first chunk.
    if zi is None:
        zi = np.zeros((sos.shape[0], 2), dtype=np.float64)

    # Filter the audio and retrieve the final filter state.
    filtered_audio, zf = sosfilt(sos, audio_data, zi=zi)

    return filtered_audio, zf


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


def envelope_in_dB(envelope_signal):
    """
    Function to compute the envelope of a signal in dB and normalized.
    Args:
        signal (numpy array): The input envelope signal.
    Returns:
        numpy array: The envelope of the signal in dB.
    """
    return 20 * np.log10(envelope_signal / np.max(np.abs(envelope_signal + 1e-10)))  # Add a small value to avoid log(0)


def compute_threshold(envelope, margin_db=25):
    """Function for computing threshold from the envelope.

    Args:
        envelope (numpy array): The envelope of the matched filter output.
    Returns:
        thresholde ( float): The median of noise plus margin.
    """
    median = np.median(envelope)
    return median * 10 ** (margin_db/20)  # 25 dB above the median


def find_pings(envelope, sample_rate, threshold, template, margin_s=0.002, hold_time=0.5):
    """
    Function to find pings in the envelope of the matched filter output.
    Args:
        envelope (numpy array): The envelope of the matched filter output.
        sample_rate (int): The sample rate of the audio data.
        threshold (float): The threshold for detecting pings (amplitude).
        template (numpy array): The template used for computing the searching window.
        hold_time (float): The hold time in seconds to avoid multiple detections of the same ping. Default is 0.5 seconds.
    Returns:
        list: A list of peak indices.
    """
    search_samples = len(template) + int(sample_rate * margin_s)    # Length of template with margin.
    hold_samples = int(hold_time * sample_rate)
    peaks = []
    i = 0
    while i < len(envelope):
        above_threshold = envelope[i:] > threshold
        crossings = np.flatnonzero(above_threshold)
        if len(crossings) == 0:
            break
        c = i + crossings[0]    # Always check the first crossing.
        window = envelope[c:c+search_samples]
        p = np.argmax(window) + c
        peaks.append(p)
        i = p + hold_samples
    return peaks
        


if __name__ == "__main__":
    print(f'Template length: {len(template)}, type of template: {template.dtype}')

    # file_paths = [
    # "recordings/data/quiet_1s.wav",
    # "recordings/data/quiet_off.wav"
    # ]
    # for file_path in file_paths:
    #     sample_rate, audio_data = read_wav_file(file_path)
    #     filtered_audio= band_pass_filter(audio_data, sample_rate, lowcut=20000, highcut=70000, order=4)
    #     matched_output = matched_filter(filtered_audio, template)  # Cross-correlate the audio segment with the template to find matches.
    #     plot_matched_filter_output(matched_output, sample_rate)
    #     envelope_output = envelope(matched_output)
    #     threshold_amplitude = compute_threshold(envelope_output)
    #     print(find_pings(envelope_output, sample_rate, threshold_amplitude, template))

    

    sample_rate, audio_data = read_wav_file("recordings/data/quiet_1s.wav")
    filtered_audio= band_pass_filter(audio_data, sample_rate, lowcut=20000, highcut=70000, order=4)
    time_now = time.time()
    segment = extract_audio_segment(filtered_audio, sample_rate, start_time=0, end_time=1)
    matched_output = matched_filter(segment, template)
    envelope_output = envelope(matched_output)
    threshold_amplitude = compute_threshold(envelope_output)
    print(find_pings(envelope_output, sample_rate, threshold_amplitude, template))
    #plot_matched_filter_output(matched_output, sample_rate)
    time_spent = time.time()-time_now
    print(time_spent)

    x = audio_data[:3 * sample_rate]          # first 3 s, raw

    # A: all at once
    sos = design_bandpass(sample_rate, low_hz=20000, high_hz=70000, order=4)
    a, _ = apply_bandpass(sos, x)

    # B: in blocks of 4096, carrying the memory
    blocks_b = []
    zi = None
    for start in range(0, len(x), 4096):
        block = x[start:start + 4096]
        # filter this block, starting with zi, and keep the new memory as zi for the next block
        # add the filtered block to blocks_b
    b = np.concatenate(blocks_b)

    # C: like B, but WITHOUT carrying the memory (start empty for every block)
          



    



    


