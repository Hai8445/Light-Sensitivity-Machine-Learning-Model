import scipy.signal
import numpy as np
import pandas as pd

import warnings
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
    # Changed from 60 to 50, due to data being recorded in UK mains rather than US
    notch_freq = 50 / nyquist_f
    b_notch, a_notch = scipy.signal.iirnotch(notch_freq, 30)

    for col in eeg_column:
        bandpass_signal = scipy.signal.filtfilt(b_band, a_band, data[col])
        data[f'{col}_filtered'] = scipy.signal.filtfilt(b_notch, a_notch, bandpass_signal)

    return data

def z_score_normalisation(data):
    # Apply z-score scaling ()
    return (data - np.mean(data)) / np.std(data)

def compute_band_powers(signal_data, fs, bands = None):
    if bands is None:
        # Frequency thresholds
        # Nyquist frequency used for gamma
        bands = {
            'delta': (0.4, 4), 'theta': (4, 8), 'alpha': (8, 12), 'beta': (12, 31), 'gamma': (31, min(128, fs / 2 - 1))
        }

    signal_data = np.asarray(signal_data, dtype = float)
    signal_data = signal_data[~np.isnan(signal_data)]

    # If too few examples
    if len(signal_data) < 8:
        return {band: 0 for band in bands}

    no_data_points = min(256, len(signal_data))
    frequencies, power_sd = scipy.signal.welch(signal_data, fs = fs, nperseg = no_data_points)

    band_powers = {}
    for band, (low, high) in bands.items():
        band_mask = (frequencies >= low) & (frequencies <= high)
        if band_mask.any():
            band_powers[band] = np.trapezoid(power_sd[band_mask], frequencies[band_mask])
        else:
            band_powers[band] = 0

    return band_powers

def user_specific_zscore_normalisation(feature_array, user_ids):
    # Group by ID and apply normalisation
    feature_norm = np.copy(feature_array)
    unique_users = np.unique(user_ids)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        
        for user in unique_users:
            # Find all rows belonging to the current user
            mask = (user_ids == user)
            user_data = feature_array[mask]
            
            # Calculate mean and std for each column, ignoring NaNs
            means = np.nanmean(user_data, axis=0)
            stds = np.nanstd(user_data, axis=0)
            
            # Prevent division by zero if a column is constant (set std to a tiny number)
            stds[stds == 0] = 1e-8
            
            # Apply normalisation: (x - mean) / std
            # All-NaN columns will safely remain NaN
            feature_norm[mask] = (user_data - means) / stds
    return feature_norm




