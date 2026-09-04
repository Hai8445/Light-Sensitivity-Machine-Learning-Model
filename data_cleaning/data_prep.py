import pandas as pd
from sklearn.model_selection import train_test_split
from data_cleaning.data_cleaning import interpolate_missing_values, butterworth_bandpass, z_score_normalisation

import glob
import os
import scipy.io as sci
import numpy as np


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

#     return x_train, x_test, y_train, y_test

# Split data into training and testing sets
# def data_splitting(data = data):
#     input_data = data.drop[dependant_variables]
#     output_data = data[dependant_variables]

#     x_train, x_test, y_train, y_test = train_test_split(input_data, output_data, test_size= 0.2, random_state = 100)

#     return x_train, x_test, y_train, y_test

def gaze_data(file):
    data = pd.read_csv(file)
    data = interpolate_missing_values(data, user_col = 'Participant ID')

    gaze_features = ['gaze_x_norm', 'gaze_y_norm', 'left_pupil_mm', 'right_pupil_mm']
    data = data.dropna(subset=gaze_features)

    x = data[gaze_features]

    y = data['task']

    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=100)

    return x_train, x_test, y_train, y_test