import scipy.signal
import numpy as np
import pandas as pd
from data_prep import data_splitting

# Change fs (frequrency signal), ask Loic
# Lowcut and highcut are the cutoff frequencies
def butterworth_bandpass(ecg_data, lowcut = 5, highcut = 15, fs = 30, order = 4):
    # Apply butterworth bandpass filter to the ECG data
    # Calculate Nyquist frequency
    nyquist_f = 0.5 * fs

    # Normalise the values
    low = lowcut/nyquist_f
    high = highcut/nyquist_f

    # Create filter coefficients
    b, a = scipy.signal.butter(order, [low, high], btype = 'band')

    # Apply the filter using filtfilt
    filtered_ecg_data = scipy.signal.filtfilt(b, a, ecg_data)

    return filtered_ecg_data


def z_score_normalisation(data):
    # Apply z-score scaling ()
    return (data - np.mean(data)) / np.std(data)




