import pandas as pd
from sklearn.model_selection import train_test_split
from data_cleaning.data_cleaning import interpolate_missing_values, butterworth_bandpass, z_score_normalisation, process_eeg_channels

import glob
import os
import scipy.io as sci
import numpy as np
import csv


def retrieve_open_source_data(data_location):
    file_list = glob.glob(f"{data_location}/*.mat")
    
    features = []
    labels = []
    participant_ids = []
    for file_path in file_list:
        filename = file_path.split('\\')[-1]

        # Remove _ from filenames 
        filename_parts = filename.split('_sub_')

        # Get subject ID and task label
        task_label = filename_parts[0] # e.g. Arithmetic, Mirror Image, Relax, Stroop

        subject_id = filename_parts[1].split('_')[0]

        # Retrieve matlab data
        matlab_data = sci.loadmat(file_path)
        raw_participant_data = matlab_data['Data']

        participant_data = np.zeros_like(raw_participant_data)

        for i in range(raw_participant_data.shape[0]):
            channel_data = raw_participant_data[i, :]
            channel_series = pd.Series(channel_data)
            channel_interp = interpolate_missing_values(channel_series).values
            channel_filtered = butterworth_bandpass(channel_interp, lowcut=0.5, highcut=45, fs=128, order=4)
            channel_normalised = z_score_normalisation(channel_filtered)

            participant_data[i, :] = channel_normalised

        # Return the data
        features.append(participant_data)
        labels.append(task_label)
        participant_ids.append(subject_id)

    x = np.array(features)
    y = np.array(labels)

    return x, y, participant_ids, labels

def format_open_source_data(data_path):
    x, y, subject_ids, labels = retrieve_open_source_data(data_path)
    print(f"Original shape of X: {x.shape}")
    
    # Flatten the data for scikit learn model
    sample_size = x.shape[0]
    x_flattened = x.reshape(sample_size, -1)
    print(f"Flattened shape of X: {x_flattened.shape}")
    
    x_train, x_test, y_train, y_test = train_test_split(x_flattened, labels, test_size=0.2, random_state=42)

    return x_train, x_test, y_train, y_test

# Split data into training and testing sets
# def data_splitting(data = data):
#     input_data = data.drop[dependant_variables]
#     output_data = data[dependant_variables]

#     x_train, x_test, y_train, y_test = train_test_split(input_data, output_data, test_size= 0.2, random_state = 100)

#     return x_train, x_test, y_train, y_test
def load_home_tested_data(folder_path):
    brainflow_file = glob.glob(os.path.join(folder_path, "BrainFlow*.csv"))[0]
    ekg_file = glob.glob(os.path.join(folder_path, "*ekg*.csv"))[0]
    gaze_file = glob.glob(os.path.join(folder_path, "*GAZE_TRACKING*.csv"))[0]
    nback_file = glob.glob(os.path.join(folder_path, "*SUMMARY*NBACK_raw*.csv"))[0]

    # Load EEG
    # with open(brainflow_file, 'rb') as f:
    #     raw = f.readline()
    # print(raw)

    eeg_df = pd.read_csv(brainflow_file, sep = '\t', header = None, engine = 'python', quoting=csv.QUOTE_NONE)

    first_col = eeg_df.columns[0]
    last_col = eeg_df.columns[-1]

    eeg_df[first_col] = eeg_df[first_col].astype(str).str.replace('"', '', regex=False).astype(float)
    eeg_df[last_col] = eeg_df[last_col].astype(str).str.replace('"', '', regex=False).astype(float)

    # print(eeg_df.shape)
    # print(eeg_df.iloc[0].tolist())

    eeg_cols = {i: f'EEG_Channel_{i}' for i in range(8)}
    eeg_cols[22] = 'unix_time'
    eeg_df = eeg_df.rename(columns=eeg_cols)

    # eeg datetime mismatched, correct to UK Timezone
    eeg_df['datetime'] = pd.to_datetime(eeg_df['unix_time'], unit='s', utc=True).dt.tz_convert('Europe/London').dt.tz_localize(None)

    # Create EEG Channels
    eeg_channels = [f'EEG_Channel_{i}' for i in range(8)]

    # Filter data
    eeg_df = process_eeg_channels(eeg_df, eeg_column = eeg_channels)

    # Load ECG
    ecg_df = pd.read_csv(ekg_file)
    # Keep raw data and LSL time
    ecg_df = ecg_df[['lsl_time', 'ekg_mv']]

    # Load Gaze data
    gaze_df = pd.read_csv(gaze_file)
    gaze_df['datetime'] = pd.to_datetime(gaze_df['UK Time'])
    gaze_features = ['gaze_x_norm', 'gaze_y_norm', 'left_pupil_mm', 'right_pupil_mm']
    # Drop missing data
    gaze_df = gaze_df[['datetime'] + gaze_features].dropna()

    # Load Labels
    nback_df = pd.read_csv(nback_file)
    nback_df['datetime'] = pd.to_datetime(nback_df['UK Time'])
    # Extract Labels we want to predict
    labels = nback_df[['datetime', 'Target vs Non-target Trial', 'Reaction Time (Correct Targets)']]

    return eeg_df, ecg_df, gaze_df, labels

def combine_home_tested_data(eeg_df, gaze_df, nback_df, window_size = '1s'):
    # Set the datetime column
    eeg_df = eeg_df.set_index('datetime').sort_index()
    gaze_df = gaze_df.set_index('datetime').sort_index()
    nback_df = nback_df.set_index('datetime').sort_index()

    # Resample to 1 second time averages - compresses 250Hz data and 60Hz data into 1Hz
    eeg_resampled = eeg_df.resample(window_size).mean()
    gaze_resampled = gaze_df.resample(window_size).mean()

    nback_resampled = nback_df[['Reaction Time (Correct Targets)']].resample(window_size).mean()

    # Combine the data features
    combined_df = pd.concat([eeg_resampled, gaze_resampled, nback_resampled], axis = 1)

    # Fill in missing N-back data
    # Drop rows with missing EEG or Gaze data

    combined_df['Reaction Time (Correct Targets)'] = combined_df['Reaction Time (Correct Targets)'].ffill()
    combined_df = combined_df.dropna(subset = ['EEG_Channel_0', 'gaze_x_norm', 'Reaction Time (Correct Targets)'])

    return combined_df


def gaze_data(file):
    data = pd.read_csv(file)
    data = interpolate_missing_values(data, user_col = 'Participant ID')

    gaze_features = ['gaze_x_norm', 'gaze_y_norm', 'left_pupil_mm', 'right_pupil_mm']
    data = data.dropna(subset=gaze_features)

    x = data[gaze_features]

    y = data['task']

    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=100)

    return x_train, x_test, y_train, y_test