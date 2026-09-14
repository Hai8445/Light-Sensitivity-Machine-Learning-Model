import scipy.signal
import numpy as np
import pandas as pd
# from data_prep import data_splitting

# Interpret missing data values
def interpolate_missing_values(data, user_col = None):
    if user_col:
        # Apply grouped linear interpolation to interpret missing values
        data = data.groupby(user_col, group_keys = False).apply(lambda group: group.interpolate(method = 'linear', limit_direction = 'both'))
    else:
        # Apply standard linear interpolation
        data = data.interpolate(method = 'linear', limit_direction = 'both')

    return data

eeg_channels = ['F3', 'F4', 'Fz', 'Cz', 'P3', 'P4', 'Pz', 'Oz']
# Change fs (frequrency signal), ask Loic
# Lowcut and highcut are the cutoff frequencies
def butterworth_bandpass(ecg_data, lowcut = 5, highcut = 15, fs = 30, order = 4):
    # Calculate Nyquist frequency
    nyquist_f = fs/2

    # Normalise the values
    low = lowcut/nyquist_f
    high = highcut/nyquist_f

    # Create filter coefficients
    b, a = scipy.signal.butter(order, [low, high], btype = 'band')

    # Apply the filter using filtfilt
    filtered_ecg_data = scipy.signal.filtfilt(b, a, ecg_data)

    return filtered_ecg_data

def butterworth_lowpass(eda_data, cutoff = 3, fs = 30, order = 4):
    nyquist_f = fs/2

    normalised_cutoff = cutoff/nyquist_f

    b, a = scipy.signal.butter(order, normalised_cutoff, btype = 'low')

    filtered_eda_data = scipy.signal.filtfilt(b, a, eda_data)

    return filtered_eda_data

def butterworth_highpass(eda_data, cutoff = 0.05, fs = 30, order = 4):
    nyquist_f = fs/2

    normalised_cutoff = cutoff/nyquist_f

    b, a = scipy.signal.butter(order, normalised_cutoff, btype = 'high')

    filtered_eda_data = scipy.signal.filtfilt(b, a, eda_data)

    return filtered_eda_data

def process_eeg_channels(data, eeg_column = eeg_channels, fs = 256.1, order = 4):
    nyquist_f = fs / 2
    low = 0.4 / nyquist_f
    high = min(128, nyquist_f - 0.1) / nyquist_f
    
    b_band, a_band = scipy.signal.butter(order, [low, high], btype = 'band')
    # Notch filter setup
    notch_freq = 60 / nyquist_f
    b_notch, a_notch = scipy.signal.iirnotch(notch_freq, 30)

    for col in eeg_column:
        bandpass_signal = scipy.signal.filtfilt(b_band, a_band, data[col])
        data[f'{col}_filtered'] = scipy.signal.filtfilt(b_notch, a_notch, bandpass_signal)

    return data

def z_score_normalisation(data):
    # Apply z-score scaling ()
    return (data - np.mean(data)) / np.std(data)

def user_specific_zscore_normalisation(data, user_col, signal_col):
    # Group by ID and apply normalisation
    data[f'{signal_col}_normalised'] = data.groupby(user_col)[signal_col].transform(lambda x: (x - x.mean()) / x.std())

    return data




