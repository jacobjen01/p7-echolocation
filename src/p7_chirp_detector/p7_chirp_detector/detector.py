"""Signal proccesing script for detecting ultrasound chirp."""

import scipy
from scipy.signal import butter, sosfilt, correlate, hilbert
import numpy as np
from scipy.fft import next_fast_len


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
    next_fast_len is a function to padd zero to the best fft matching.
    Args:
        signal (numpy array): The input signal.
    Returns:
        numpy array: The envelope of the signal.
    """
    n = len(signal)
    # Find an FFT-friendly length, padding the signal with zeros if needed.
    N = next_fast_len(n)
    analytic_signal = hilbert(signal, N=N)
    return np.abs(analytic_signal[:n])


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
        