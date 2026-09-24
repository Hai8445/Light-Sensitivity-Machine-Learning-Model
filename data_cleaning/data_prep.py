# Each new dataset will require a new retrieve and format function 
import pandas as pd
from sklearn.model_selection import train_test_split, GroupShuffleSplit
from data_cleaning.data_cleaning import interpolate_missing_values, butterworth_bandpass, z_score_normalisation, process_eeg_channels, compute_band_powers, user_specific_zscore_normalisation

import glob
import os
import scipy.io as sci
import numpy as np
import csv
from pathlib import Path

# Define feature lengths
# Makes feature paramets easy to edit
EEG_BANDS = ['delta', 'theta', 'alpha', 'beta', 'gamma']
CLARE_EEG_CHANNELS = ['TP9', 'AF7', 'AF8', 'TP10']

def home_eeg_channel_names(num_channels):
    return [f'Channel_{i}' for i in range(num_channels)]

def extract_eeg_features(row, channels, prefix, bands = EEG_BANDS):
    features = {}
    for channel in channels:
        for band in bands:
            features[f'{prefix}_{channel}_{band}'] = row.get(f'EEG_{channel}_filtered_{band}', np.nan)
    return features

def extract_gaze_features(row, x_col, y_col, left_pupil_col, right_pupil_col):
    return {
        'gaze_x': row.get(x_col, np.nan),
        'gaze_y': row.get(y_col, np.nan),
        'pupil_left': row.get(left_pupil_col, np.nan),
        'pupil_right': row.get(right_pupil_col, np.nan)
    }

def extract_ecg_features(row, col):
    return {'ecg': row.get(col, np.nan)}

def extract_eda_features(row, col):
    return {'eda': row.get(col, np.nan)}

def build_clare_feature_row(row):
    features = {}
    features.update(extract_eeg_features(row, channels = CLARE_EEG_CHANNELS, prefix = 'clare_eeg'))
    features.update(extract_gaze_features(row, 'Gaze_ET_GazeLeftx', 'Gaze_ET_GazeLefty', 'Gaze_ET_PupilLeft', 'Gaze_ET_PupilRight'))
    features.update(extract_eda_features(row, 'EDA_GSR Conductance CAL'))
    features.update(extract_ecg_features(row, 'ECG_ECG LA-RA CAL'))
    return features

def build_home_feature_row(row, channels):
    features = {}
    features.update(extract_eeg_features(row, channels = channels, prefix = 'home_eeg'))
    features.update(extract_gaze_features(row, 'gaze_x_norm', 'gaze_y_norm', 'left_pupil_mm', 'right_pupil_mm'))
    features.update(extract_ecg_features(row, 'ekg_mv'))

    return features

def all_feature_columns(home_channels):
    empty_row = pd.Series(dtype = object)
    clare_cols = set(build_clare_feature_row(empty_row).keys())
    home_cols = set(build_home_feature_row(empty_row, channels = home_channels).keys())
    return sorted(clare_cols| home_cols)

def retrieve_open_source_data(data_location, time_interval = 1, fs = 128):
    file_list = glob.glob(f"{data_location}/*.mat")
    
    features = []
    labels = []
    participant_ids = []

    interval_samples = int(time_interval * fs)
    for file_path in file_list:
        # ideal filename to prevent data leakage
        filename = os.path.basename(file_path)

        # Remove _ from filenames 
        filename_parts = filename.split('_sub_')

        # Get subject ID and task label
        task_label = filename_parts[0] # e.g. Arithmetic, Mirror Image, Relax, Stroop
        subject_id = filename_parts[1].split('_')[0]

        if 'relax' in task_label.lower():
            binary_label = 0
        else:
            binary_label = 1

        # Retrieve matlab data
        matlab_data = sci.loadmat(file_path)
        raw_participant_data = matlab_data['Data']

        participant_data = np.zeros_like(raw_participant_data, dtype = float)

        # Filter and normalise each brainwave channel
        for i in range(raw_participant_data.shape[0]):
            channel_data = raw_participant_data[i, :]
            channel_series = pd.Series(channel_data)
            channel_interp = interpolate_missing_values(channel_series).values
            channel_filtered = butterworth_bandpass(channel_interp, lowcut=0.5, highcut=45, fs=128, order=4)
            channel_normalised = z_score_normalisation(channel_filtered)

            participant_data[i, :] = channel_normalised

        # Time slicing
        num_channels, total_samples = participant_data.shape
        num_intervals = total_samples // interval_samples

        for t in range(num_intervals):
            start = t * interval_samples
            end = start + interval_samples

            # Get a one second chunk from all channels
            sectioned_data = participant_data[:, start:end]

            features.append(sectioned_data)
            labels.append(binary_label)
            participant_ids.append(subject_id)


    x = np.array(features)
    y = np.array(labels)

    return x, y, participant_ids, y

def format_open_source_data(data_path):
    x, y, subject_ids, labels = retrieve_open_source_data(data_path, time_interval = 1, fs = 128)
    print(f"Original shape of X: {x.shape}")
    
    # Flatten the data for scikit learn model
    sample_size = x.shape[0]
    x_flattened = x.reshape(sample_size, -1)
    print(f"Flattened shape of X: {x_flattened.shape}")
    
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_index, test_index = next(gss.split(x_flattened, labels, groups = subject_ids))
 
    x_train, x_test = x_flattened[train_index], x_flattened[test_index]
    y_train, y_test = np.array(labels)[train_index], np.array(labels)[test_index]
 
    return x_train, x_test, y_train, y_test

# Split data into training and testing sets
# def data_splitting(data = data):
#     input_data = data.drop[dependant_variables]
#     output_data = data[dependant_variables]

#     x_train, x_test, y_train, y_test = train_test_split(input_data, output_data, test_size= 0.2, random_state = 100)

#     return x_train, x_test, y_train, y_test
def load_home_tested_data(folder_path, num_eeg_channels = 8, timestamp_col_index = 22):
    brainflow_file = glob.glob(os.path.join(folder_path, "*BrainFlow*.csv"))[0]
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

    eeg_cols = {i: f'EEG_Channel_{i}' for i in range(num_eeg_channels)}
    eeg_cols[timestamp_col_index] = 'unix_time'
    eeg_df = eeg_df.rename(columns=eeg_cols)

    # eeg datetime mismatched, correct to UK Timezone
    eeg_df['datetime'] = pd.to_datetime(eeg_df['unix_time'], unit='s', utc=True).dt.tz_convert('Europe/London').dt.tz_localize(None)

    # Create EEG Channels
    eeg_channels = [f'EEG_Channel_{i}' for i in range(num_eeg_channels)]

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
    nback_df['Reaction Time (Correct Targets)'] = nback_df['Reaction Time (Correct Targets)'] - nback_df['task_time'] * 1000
    # Extract Labels we want to predict
    labels = nback_df[['datetime', 'Target vs Non-target Trial', 'Reaction Time (Correct Targets)']]

    return eeg_df, ecg_df, gaze_df, labels

def create_home_only_dataset(home_tested_path, num_eeg_channels = 8):
    eeg_df, ecg_df, gaze_df, nback_df = load_home_tested_data(home_tested_path)
    combined_df = combine_home_tested_data(eeg_df, ecg_df, gaze_df, nback_df)
    print(f"combined_df shape: {combined_df.shape}")

    bands = ['delta', 'theta', 'alpha', 'beta', 'gamma']
    home_channels = home_eeg_channel_names(num_eeg_channels)
    home_feature_rows = [build_home_feature_row(row, channels = home_channels) for _, row in combined_df.iterrows()]
    home_feature_df = pd.DataFrame(home_feature_rows).reindex(columns = all_feature_columns(home_channels))
    x_home = home_feature_df.values

    y_raw = combined_df['Reaction Time (Correct Targets)']
    median_reaction_time = y_raw.median()
    y_home = (y_raw > median_reaction_time).astype(int).values
    home_ids = np.array(['Home_User'] * len(y_home))

    # Keep a block on one side of the group split
    event_ids = (y_raw != y_raw.shift()).cumsum().values


    x_home = user_specific_zscore_normalisation(x_home, home_ids)
    print(f"home_features count: {len(home_feature_rows)}") 
    print(f"x_home shape: {x_home.shape}") 

    return x_home, y_home, home_ids, event_ids

def eeg_band_power_features(df, channels, fs, window = '1s', group_col = None):
    band_names = ['delta', 'theta', 'alpha', 'beta', 'gamma']

    if group_col is None:
        groups = df.resample(window)
    else:
        groups = df.groupby(group_col)

    rows = []
    keys = []

    for key, window_df in groups:
        row = {}
        for channel in channels:
            if channel in window_df.columns:
                channel_data = window_df[channel].dropna()
                if len(channel_data) == 0:
                    band_powers = {band: np.nan for band in band_names}
                else:
                    band_powers = compute_band_powers(channel_data.values, fs = fs)
            else:
                band_powers = {band: 0 for band in band_names}

            for band in band_names:
                row[f'{channel}_{band}'] = band_powers[band]

        rows.append(row)
        keys.append(key)

    result = pd.DataFrame(rows)

    if group_col is not None:
        result[group_col] = keys
    else:
        result.index = pd.DatetimeIndex(keys, name = df.index.name)

    return result


def combine_home_tested_data(eeg_df, ecg_df, gaze_df, nback_df, window_size = '1s', eeg_fs = 256.1):
    # Set the datetime column
    eeg_df = eeg_df.set_index('datetime').sort_index()
    gaze_df = gaze_df.set_index('datetime').sort_index()
    nback_df = nback_df.set_index('datetime').sort_index()

    session_start_walltime = eeg_df.index.min()
    lsl_time_at_start = ecg_df['lsl_time'].min()

    ecg_df['datetime'] = session_start_walltime + pd.to_timedelta(ecg_df['lsl_time'] - lsl_time_at_start, unit='s')
    ecg_df = ecg_df.set_index('datetime').sort_index()

    # Use Welch's method to resample EEG data
    eeg_channels_filtered = [f'EEG_Channel_{i}_filtered' for i in range(8)]
    eeg_resampled = eeg_band_power_features(eeg_df, eeg_channels_filtered, fs = eeg_fs, window = window_size)

    # Resample to 1 second time averages - compresses 250Hz data and 60Hz data into 1Hz
    gaze_resampled = gaze_df.resample(window_size).mean()
    ecg_resampled = ecg_df[['ekg_mv']].resample(window_size).mean()
    nback_resampled = nback_df[['Reaction Time (Correct Targets)']].resample(window_size).mean()

    # Combine the data features
    combined_df = pd.concat([eeg_resampled, ecg_resampled, gaze_resampled, nback_resampled], axis=1)
    # Fill in missing N-back data
    # Drop rows with missing EEG or Gaze data

    combined_df['Reaction Time (Correct Targets)'] = combined_df['Reaction Time (Correct Targets)'].ffill()
    combined_df = combined_df.dropna(subset = ['EEG_Channel_0_filtered_alpha', 'gaze_x_norm', 'Reaction Time (Correct Targets)'])

    return combined_df


def load_clare_dataset(file_path, fs = 250):
    clare_path = Path(file_path)

    eeg_path = clare_path / "EEG"
    if not eeg_path.exists():
        return pd.DataFrame()
    
    subjects = [d.name for d in (clare_path / "EEG").iterdir() if d.is_dir()]

    all_subject_data = []

    for subject_id in subjects:
        subject_dfs = []

        data_paths = {
            'EEG': clare_path / "EEG" / subject_id,
            'Gaze': clare_path / "Gaze" / subject_id,
            'ECG': clare_path / "ECG" / subject_id,
            'EDA': clare_path / "EDA" / subject_id
        }

        for name, path in data_paths.items():
            if not path.exists():
                continue

            # Find "experimental" files
            files = list(path.glob("*exp*.csv"))
            data = []

            for file in files:
                try:
                    df = pd.read_csv(file)
                except pd.errors.EmptyDataError:
                    continue

                if 'Timestamp' in df.columns:
                    df['Second'] = df['Timestamp'].astype(int)
                    

                    if name == 'EEG':
                        df = interpolate_missing_values(df)
                        available_cols = [c for c in ['TP9', 'AF7', 'AF8', 'TP10'] if c in df.columns]
                        if available_cols:
                            df = process_eeg_channels(df, eeg_column = available_cols, fs = fs)
                            filtered_cols = [f'{c}_filtered' for c in available_cols]
                            df_1hz = eeg_band_power_features(df, filtered_cols, fs = fs, group_col = 'Second')
                        else:
                            df_1hz = df.groupby('Second').mean().reset_index()

                    # Group by second (time) index to compress high frequency data to 1Hz
                    else:
                        df_1hz = df.groupby('Second').mean().reset_index()
                        
                    data.append(df_1hz)

            if data:
                combined_data = pd.concat(data, ignore_index = True)
                combined_data = combined_data.rename(columns = {c: f"{name}_{c}" for c in combined_data.columns if c != 'Second'})
                subject_dfs.append(combined_data)

        # Merge all data on to the Second index
        if subject_dfs:
            subject = subject_dfs[0]
            for i in range(1, len(subject_dfs)):
                subject = pd.merge(subject, subject_dfs[i], on = 'Second', how = 'inner')

            # Outputs how much data and how many gaps each subject is contributing (after merge)
            if len(subject) > 1:
                seconds = np.sort(subject['Second'].values)
                expected_span = seconds[-1] - seconds[0] + 1
                dropped = expected_span - len(seconds)
                print(f"Subject {subject_id}: {len(seconds)} seconds kept, {dropped} gaps within a {expected_span}s span")

            subject['Participant ID'] = subject_id
            # Label extraction 

            label_file = clare_path / "Labels" / f"{subject_id}.csv"
            if label_file.exists():
                label_df = pd.read_csv(label_file)
                
                # Assuming the file is just sequential cognitive levels per row/second
                # Take the mean cognitive load across the 4 levels for that second
                if len(label_df.columns) == 4: 
                    mean_levels = label_df.mean(axis=1)
                    
                    # Ensure label length matches the merged sensor data length
                    min_len = min(len(subject), len(mean_levels))
                    subject = subject.iloc[:min_len].copy()
                    
                    # 1 if cognitive load is above median, 0 if below
                    median_level = mean_levels.median()
                    second_labels = pd.DataFrame({
                        'Second': np.arange(len(mean_levels)),
                        'Binary_Label': (mean_levels > median_level).astype(int).values
                    })
                    subject = pd.merge(subject, second_labels, on = 'Second', how = 'inner')
                    
                else:
                    # Fallback if label structure is unexpected
                    subject['Binary_Label'] = 0 
            else:
                # Fallback if label file is missing
                subject['Binary_Label'] = 0

            all_subject_data.append(subject)

    if all_subject_data:
        return pd.concat(all_subject_data, ignore_index = True)
    else:
        return pd.DataFrame()
    
def create_main_dataset(clare_path, home_tested_path):
    # Retrieve clare data
    clare_df = load_clare_dataset(clare_path)
    clare_features = []

    bands = ['delta', 'theta', 'alpha', 'beta', 'gamma']
    clare_channels = ['TP9', 'AF7', 'AF8', 'TP10']
    home_channels = [f'Channel_{i}' for i in range(8)]
    for index, row in clare_df.iterrows():
        feature_vector = [np.nan] * 40
        for channel in clare_channels:
            for band in bands:
                feature_vector.append(row.get(f'EEG_{channel}_filtered_{band}', 0))

        feature_vector.extend([
            row.get('Gaze_ET_GazeLeftx', 0), row.get('Gaze_ET_GazeLefty', 0), 
            row.get('Gaze_ET_PupilLeft', 0), row.get('Gaze_ET_PupilRight', 0), 
            row.get('EDA_GSR Conductance CAL', 0),
            row.get('ECG_ECG LA-RA CAL', 0)
        ])
        clare_features.append(feature_vector)

    x_clare = np.array(clare_features)
    y_clare = clare_df['Binary_Label'].values
    clare_ids = clare_df['Participant ID'].values

    x_clare = user_specific_zscore_normalisation(x_clare, clare_ids)

    # Retrieve and format home tested data
    eeg_df, ecg_df, gaze_df, nback_df = load_home_tested_data(home_tested_path)
    combined_home_tested_data = combine_home_tested_data(eeg_df, ecg_df, gaze_df, nback_df)

    home_tested_data_features = []
    for index, row in combined_home_tested_data.iterrows():
        feature_vector = []
        for channel in home_channels:
            for band in bands:
                feature_vector.append(row.get(f'EEG_{channel}_filtered_{band}', 0))
        feature_vector.extend([np.nan] * 20)

        feature_vector.extend([
            row.get('gaze_x_norm', 0), row.get('gaze_y_norm', 0), 
            row.get('left_pupil_mm', 0), row.get('right_pupil_mm', 0),
            np.nan,  # Missing EDA in home dataset
            row.get('ekg_mv', 0) # Home ECG
        ])
        # feature_vector = [
        #     row.get('EEG_Channel_0_filtered_alpha', 0), row.get('EEG_Channel_1_filtered_alpha', 0), row.get('EEG_Channel_2_filtered_alpha', 0), row.get('EEG_Channel_3_filtered_alpha', 0),
        #     row.get('EEG_Channel_4_filtered_alpha', 0), row.get('EEG_Channel_5_filtered_alpha', 0), row.get('EEG_Channel_6_filtered_alpha', 0), row.get('EEG_Channel_7_filtered_alpha', 0),
        #     np.nan, np.nan, np.nan, np.nan,
        #     row.get('gaze_x_norm', 0), row.get('gaze_y_norm', 0), row.get('left_pupil_mm', 0), row.get('right_pupil_mm', 0),
        #     np.nan,  # Missing EDA in home dataset
        #     row.get('ekg_mv', 0), # Placeholder for ECG
        # ]
        home_tested_data_features.append(feature_vector)

    x_home_features = np.array(home_tested_data_features)

    # Convert Reaction time to binary (1 = slow, 0 = fast)
    # Home tested data labels
    y_home_tested_data_raw = combined_home_tested_data['Reaction Time (Correct Targets)']
    median_reaction_time = y_home_tested_data_raw.median()
    y_home_tested_data = (y_home_tested_data_raw > median_reaction_time).astype(int).values

    home_subject_ids = ['Home_User'] * len(y_home_tested_data)

    # Merge and shuffle datasets
    x_home_features = user_specific_zscore_normalisation(x_home_features, home_subject_ids)
    x_combined = np.vstack((x_clare, x_home_features))
    y_combined = np.concatenate((y_clare, y_home_tested_data))
    combined_subject_ids = np.concatenate((clare_ids, home_subject_ids))

    print(f"Main Dataset X shape: {x_combined.shape}")
    print(f"Main Dataset Y shape: {y_combined.shape}")

    # drop any row with NaNs before splitting.
    # valid_mask = ~np.isnan(x_combined).any(axis=1)
    # dropped = (~valid_mask).sum()
    # undropped = (valid_mask).sum()
    # if dropped:
    #     print(f"Dropping {dropped} rows with NaN")
    # if undropped:
    #     print(f"{undropped} valid rows in CLARE dataset")
    # x_combined = x_combined[valid_mask]
    # y_combined = y_combined[valid_mask]
    # combined_subject_ids = combined_subject_ids[valid_mask]

    # Shuffle data
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_index, test_index = next(gss.split(x_combined, y_combined, groups = combined_subject_ids))
    
    # x_train = x_combined[train_index]
    # x_test = x_combined[test_index]
    # y_train = y_combined[train_index]
    # y_test = y_combined[test_index]
    
    # # Split for training
    # x_train, x_test, y_train, y_test = train_test_split(x_combined, y_combined, test_size=0.2, random_state=42)
    
    return x_combined, y_combined, combined_subject_ids
    # maybe uncomment BELOW
    # return x_combined[train_index], x_combined[test_index], y_combined[train_index], y_combined[test_index], combined_subject_ids[test_index]

def create_main_eeg_dataset(clare_path, home_tested_path):

    x_open_source, y_open_source, open_source_subject_ids, _ = retrieve_open_source_data(clare_path, time_interval = 1, fs = 128)

    # Isolate the 8 channels that match home_tested_data
    target_channel_indices = [4, 29, 1, 0, 12, 21, 16, 17]
    x_open_source_8channels = x_open_source[:, target_channel_indices, :]

    # Calculate the mean of 128 time steps
    x_open_source_features = np.mean(x_open_source_8channels, axis = 2)

    # Retrieve and format home tested data
    eeg_df, ecg_df, gaze_df, nback_df = load_home_tested_data(home_tested_path)
    combined_home_tested_data = combine_home_tested_data(eeg_df, ecg_df, gaze_df, nback_df)

    eeg_cols = [f'EEG_Channel_{i}' for i in range(8)]
    x_home_features = combined_home_tested_data[eeg_cols].values

    # Convert Reaction time to binary (1 = slow, 0 = fast)
    y_home_tested_data_raw = combined_home_tested_data['Reaction Time (Correct Targets)']
    median_reaction_time = y_home_tested_data_raw.median()
    y_home_tested_data = (y_home_tested_data_raw > median_reaction_time).astype(int).values
    home_subject_ids = ['Home_User'] * len(y_home_tested_data)

    # Merge datasets
    x_combined = np.vstack((x_open_source_features, x_home_features))
    y_combined = np.concatenate((y_open_source, y_home_tested_data))

    # Merge subject IDs
    combined_subject_ids = np.concatenate((open_source_subject_ids, home_subject_ids))

    print(f"Main Dataset X shape: {x_combined.shape}")
    print(f"Main Dataset Y shape: {y_combined.shape}")

    # Shuffle data
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_index, test_index = next(gss.split(x_combined, y_combined, groups=combined_subject_ids))

    # Split for training
    x_train = x_combined[train_index]
    x_test = x_combined[test_index]
    y_train = y_combined[train_index]
    y_test = y_combined[test_index]
        
    return x_train, x_test, y_train, y_test

def gaze_data(file):
    data = pd.read_csv(file)
    data = interpolate_missing_values(data, user_col = 'Participant ID')

    gaze_features = ['gaze_x_norm', 'gaze_y_norm', 'left_pupil_mm', 'right_pupil_mm']
    data = data.dropna(subset=gaze_features)

    x = data[gaze_features]

    y = data['task']

    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=100)

    return x_train, x_test, y_train, y_test