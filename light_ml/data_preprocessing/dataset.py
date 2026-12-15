# Each new dataset will require a new retrieve and format function 
import pandas as pd
from sklearn.model_selection import train_test_split, GroupShuffleSplit
from light_ml.data_preprocessing.signal_processing import interpolate_missing_values, butterworth_bandpass, z_score_normalisation, process_eeg_channels, compute_band_powers, user_specific_zscore_normalisation
from light_ml.config import NUM_EEG_CHANNELS, EEG_FS, LABEL_MAX_GAP_SECONDS, validate_session_name, HOME_DATA_ROOT, EXCLUDE_SESSIONS, session_group_id

import glob
import json
import os
import joblib
import scipy.io as sci
import numpy as np
import csv
# re reads the experiment number from file names and label column names
import re
from pathlib import Path

# Define feature lengths
# Makes feature paramets easy to edit
EEG_BANDS = ['delta', 'theta', 'alpha', 'beta', 'gamma']
CLARE_EEG_CHANNELS = ['TP9', 'AF7', 'AF8', 'TP10']

BRAINFLOW_TIMESTAMP_COLUMN = {8: 22, 16: 30}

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

SESSION_FILES = {'eeg': 'eeg.csv', 'ecg': 'ecg.csv', 'gaze': 'gaze.csv', 'labels': 'labels.csv'}

def load_home_tested_data(folder_path, num_eeg_channels = NUM_EEG_CHANNELS, timestamp_col_index = None):
    paths = {key: os.path.join(folder_path, name) for key, name in SESSION_FILES.items()}
    missing = [p for p in paths.values() if not os.path.exists(p)]
    if missing:
        raise FileNotFoundError(f"{folder_path} is missing {missing}. Run: python -m light_ml.data_preprocessing.prepare_sessions")
 
    # Load EEG (already cropped to the block and resampled to EEG_FS by prepare_sessions.py)
    eeg_df = pd.read_csv(paths['eeg'])
    eeg_channels = [f'EEG_Channel_{i}' for i in range(num_eeg_channels)]
    found = [c for c in eeg_df.columns if c.startswith('EEG_Channel_')]
    absent = [c for c in eeg_channels if c not in eeg_df.columns]
    if absent:
        raise ValueError(f"{paths['eeg']} has {len(found)} EEG channels but NUM_EEG_CHANNELS = {num_eeg_channels}. "
                         "Re-run prepare_sessions.py or change NUM_EEG_CHANNELS in config.py (then retrain).")

    eeg_df['datetime'] = pd.to_datetime(eeg_df['unix_time'], unit='s', utc=True).dt.tz_convert('Europe/London').dt.tz_localize(None)
 
    # Filter data (fs must match the rate the file was written at)
    eeg_df = process_eeg_channels(eeg_df, eeg_column = eeg_channels, fs = EEG_FS)
 
    # Load ECG (unix_time + ekg_mv)
    ecg_df = pd.read_csv(paths['ecg'])[['unix_time', 'ekg_mv']]
 
    # Load Gaze data
    gaze_df = pd.read_csv(paths['gaze'])
    gaze_df['datetime'] = pd.to_datetime(gaze_df['UK Time'])
    gaze_features = ['gaze_x_norm', 'gaze_y_norm', 'left_pupil_mm', 'right_pupil_mm']
    # Drop missing data
    gaze_df = gaze_df[['datetime'] + gaze_features].dropna()
 
    # Load Labels
    labels_df = pd.read_csv(paths['labels'])
    labels_df['datetime'] = pd.to_datetime(labels_df['UK Time'], format = 'ISO8601')
    labels_df['task_start'] = pd.to_datetime(labels_df['task_start'], format = 'ISO8601')
    labels_df['task_end'] = pd.to_datetime(labels_df['task_end'], format = 'ISO8601')

    # Extract labels we want to predict
    labels = labels_df[['datetime', 'task', 'task_start', 'task_end', 'Reaction Time (Correct Targets)']]
 
    return eeg_df, ecg_df, gaze_df, labels

def load_session_ratings(folder_path):
    path = os.path.join(folder_path, 'ratings.json')
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)

def resample_task_labels(labels_df, window_size = '1s', max_gap_seconds = LABEL_MAX_GAP_SECONDS):
    pieces = []
    limit = int(max_gap_seconds / pd.Timedelta(window_size).total_seconds())
    for task, rows in labels_df.groupby('task', sort = False):
        start = rows['task_start'].iloc[0].floor(window_size)
        seconds = pd.date_range(start, rows['task_end'].iloc[0], freq = window_size, inclusive = 'left')
        reaction = rows.set_index('datetime').sort_index()['Reaction Time (Correct Targets)'].resample(window_size).mean()
        piece = pd.DataFrame({'Reaction Time (Correct Targets)': reaction.reindex(seconds).ffill(limit = limit), 'task': task}, index = seconds)
        pieces.append(piece)

    return pd.concat(pieces).sort_index()

def slow_labels(combined_df):
    reaction = combined_df['Reaction Time (Correct Targets)']
    median_by_task = reaction.groupby(combined_df['task']).transform('median')

    return (reaction > median_by_task).astype(int)

def create_home_only_dataset(home_tested_path, num_eeg_channels = NUM_EEG_CHANNELS, return_tasks = False):
    eeg_df, ecg_df, gaze_df, nback_df = load_home_tested_data(home_tested_path, num_eeg_channels = num_eeg_channels)
    combined_df = combine_home_tested_data(eeg_df, ecg_df, gaze_df, nback_df, num_eeg_channels = num_eeg_channels)
    print(f"combined_df shape: {combined_df.shape}")

    bands = ['delta', 'theta', 'alpha', 'beta', 'gamma']
    home_channels = home_eeg_channel_names(num_eeg_channels)
    home_feature_rows = [build_home_feature_row(row, channels = home_channels) for _, row in combined_df.iterrows()]
    home_feature_df = pd.DataFrame(home_feature_rows).reindex(columns = all_feature_columns(home_channels))
    x_home = home_feature_df.values

    y_raw = combined_df['Reaction Time (Correct Targets)']
    y_home = slow_labels(combined_df).values
    home_ids = np.array(['Home_User'] * len(y_home))

    # Keep a block on one side of the group split
    event_ids = ((y_raw != y_raw.shift()) | (combined_df['task'] != combined_df['task'].shift())).cumsum().values


    x_home = user_specific_zscore_normalisation(x_home, home_ids)
    print(f"home_features count: {len(home_feature_rows)}") 
    print(f"x_home shape: {x_home.shape}") 

    if return_tasks:
        return x_home, y_home, home_ids, event_ids, combined_df['task'].values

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


def combine_home_tested_data(eeg_df, ecg_df, gaze_df, nback_df, window_size = '1s', eeg_fs = EEG_FS, num_eeg_channels = NUM_EEG_CHANNELS):
    # Set the datetime column
    eeg_df = eeg_df.set_index('datetime').sort_index()
    gaze_df = gaze_df.set_index('datetime').sort_index()
    ecg_df = ecg_df.copy()

    if 'unix_time' in ecg_df.columns:
        ecg_df['datetime'] = pd.to_datetime(ecg_df['unix_time'], unit='s', utc=True).dt.tz_convert('Europe/London').dt.tz_localize(None)
    else:
        session_start_walltime = eeg_df.index.min()
        lsl_time_at_start = ecg_df['lsl_time'].min()
        ecg_df['datetime'] = session_start_walltime + pd.to_timedelta(ecg_df['lsl_time'] - lsl_time_at_start, unit='s')

    ecg_df = ecg_df.set_index('datetime').sort_index()

    # Use Welch's method to resample EEG data
    eeg_channels_filtered = [f'EEG_Channel_{i}_filtered' for i in range(num_eeg_channels)]
    eeg_resampled = eeg_band_power_features(eeg_df, eeg_channels_filtered, fs = eeg_fs, window = window_size)

    # Resample to 1 second time averages - compresses 250Hz data and 60Hz data into 1Hz
    gaze_resampled = gaze_df.resample(window_size).mean()
    ecg_resampled = ecg_df[['ekg_mv']].resample(window_size).mean()
    nback_resampled = resample_task_labels(nback_df, window_size)

    # Combine the data features
    combined_df = pd.concat([eeg_resampled, ecg_resampled, gaze_resampled, nback_resampled], axis=1)
    # Fill in missing N-back data
    # Drop rows with missing EEG or Gaze data

    combined_df = combined_df.dropna(subset = ['EEG_Channel_0_filtered_alpha', 'gaze_x_norm', 'Reaction Time (Correct Targets)'])

    return combined_df


# CLARE label files hold one rating per experiment (column level_<n>) every 10 seconds (54 rows for a ~540 s experiment)
CLARE_LABEL_SECONDS_PER_ROW = 10

def _find_subdir(parent, name):
    # Folder names differ in case between CLARE downloads (Gaze / GAZE), so match without regard to case
    if parent is None or not parent.exists():
        return None
    for d in parent.iterdir():
        if d.is_dir() and d.name.lower() == name.lower():
            return d
    return None

def _experiment_number(file):
    match = re.search(r'(\d+)\.csv$', file.name)
    return int(match.group(1)) if match else None

# CLARE recordings are 256 Hz (timestamps step by 1/256 s), the default was 250
def load_clare_dataset(file_path, fs = 256):
    clare_path = Path(file_path)

    # Find the folders without regard to upper or lower case
    eeg_root = _find_subdir(clare_path, "EEG")
    if eeg_root is None:
        return pd.DataFrame()

    subjects = [d.name for d in eeg_root.iterdir() if d.is_dir()]
    label_root = _find_subdir(clare_path, "Labels")

    all_subject_data = []

    for subject_id in subjects:
        subject_dfs = []

        for name in ['EEG', 'Gaze', 'ECG', 'EDA']:
            root = _find_subdir(clare_path, name)
            path = root / subject_id if root is not None else None
            if path is None or not path.exists():
                continue

            # Find "experimental" files
            # Sorted so the experiments are always read in the same order
            files = sorted(path.glob("*exp*.csv"))
            data = []

            for file in files:
                experiment = _experiment_number(file)
                if experiment is None:
                    continue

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

                    # Tag every row with its experiment so signals are only joined within the same experiment
                    df_1hz['Experiment'] = experiment
                    data.append(df_1hz)

            if data:
                combined_data = pd.concat(data, ignore_index = True)
                # Experiment keeps its name so the merge below can use it
                combined_data = combined_data.rename(columns = {c: f"{name}_{c}" for c in combined_data.columns if c not in ('Second', 'Experiment')})
                subject_dfs.append(combined_data)

        # Merge all data on to the experiment and Second index
        if subject_dfs:
            subject = subject_dfs[0]
            for i in range(1, len(subject_dfs)):
                # Joining on Second alone matched every experiment against every other, so join on both keys
                subject = pd.merge(subject, subject_dfs[i], on = ['Experiment', 'Second'], how = 'inner')

            subject = subject.sort_values(['Experiment', 'Second']).reset_index(drop = True)

            # Outputs how much data and how many gaps each experiment is contributing (after merge)
            for experiment, part in subject.groupby('Experiment'):
                seconds = part['Second'].values
                expected_span = seconds[-1] - seconds[0] + 1
                dropped = expected_span - len(seconds)
                print(f"Subject {subject_id} experiment {experiment}: {len(seconds)} seconds kept, {dropped} gaps within a {expected_span}s span")

            subject['Participant ID'] = subject_id
            # Label extraction

            # Labels folder found without regard to case
            label_file = label_root / f"{subject_id}.csv" if label_root is not None else None
            if label_file is not None and label_file.exists():
                label_df = pd.read_csv(label_file)

                # Each column (level_<n>) is the rating series of experiment <n>, one rating per 10 s, and was
                # previously averaged across experiments and treated as one rating per second
                level_columns = {}
                for i, column in enumerate(label_df.columns):
                    match = re.search(r'(\d+)$', str(column))
                    if match:
                        level_columns[int(match.group(1))] = i

                ratings = label_df.apply(pd.to_numeric, errors = 'coerce').to_numpy(dtype = float)
                if len(level_columns) == 0 or np.isnan(ratings).all():
                    print(f"Subject {subject_id}: label file has no usable ratings, labels set to 0")
                    subject['Binary_Label'] = 0
                else:
                    # 1 if the rating is above the subject's median rating, 0 otherwise
                    median_level = np.nanmedian(ratings)

                    elapsed = subject['Second'] - subject.groupby('Experiment')['Second'].transform('min')
                    rows = (elapsed // CLARE_LABEL_SECONDS_PER_ROW).astype(int).to_numpy()
                    columns = subject['Experiment'].map(level_columns)

                    rating = np.full(len(subject), np.nan)
                    has_column = columns.notna().to_numpy()
                    in_range = has_column & (rows < ratings.shape[0])
                    rating[in_range] = ratings[rows[in_range], columns[in_range].astype(int).to_numpy()]

                    subject['Binary_Label'] = np.where(np.isnan(rating), np.nan, (rating > median_level).astype(float))
                    # Seconds with no rating (a missing experiment column or the unrated tail) cannot be used
                    subject = subject.dropna(subset = ['Binary_Label']).copy()
                    subject['Binary_Label'] = subject['Binary_Label'].astype(int)
            else:
                # Fallback if label file is missing
                print(f"Subject {subject_id}: no label file, labels set to 0")
                subject['Binary_Label'] = 0

            all_subject_data.append(subject)

    if all_subject_data:
        return pd.concat(all_subject_data, ignore_index = True)
    else:
        return pd.DataFrame()

def create_clare_dataset(clare_path, num_eeg_channels = NUM_EEG_CHANNELS):
    clare_df = load_clare_dataset(clare_path)
    columns = all_feature_columns(home_eeg_channel_names(num_eeg_channels))
    clare_rows = [build_clare_feature_row(row) for _, row in clare_df.iterrows()]
    x_clare = pd.DataFrame(clare_rows).reindex(columns = columns).values.astype(float)
    y_clare = clare_df['Binary_Label'].values
    clare_ids = clare_df['Participant ID'].values

    x_clare = user_specific_zscore_normalisation(x_clare, clare_ids)
    return x_clare, y_clare, clare_ids

def create_main_dataset(clare_path, home_tested_path, num_eeg_channels = NUM_EEG_CHANNELS):
    # Retrieve clare data
    x_clare, y_clare, clare_ids = create_clare_dataset(clare_path, num_eeg_channels = num_eeg_channels)

    # Retrieve and format home tested data
    eeg_df, ecg_df, gaze_df, nback_df = load_home_tested_data(home_tested_path, num_eeg_channels = num_eeg_channels)
    combined_home_tested_data = combine_home_tested_data(eeg_df, ecg_df, gaze_df, nback_df, num_eeg_channels = num_eeg_channels)

    home_channels = home_eeg_channel_names(num_eeg_channels)
    home_rows = [build_home_feature_row(row, channels = home_channels) for _, row in combined_home_tested_data.iterrows()]
    x_home_features = pd.DataFrame(home_rows).reindex(columns = all_feature_columns(home_channels)).values.astype(float)

    # Convert Reaction time to binary (1 = slow, 0 = fast)
    # Home tested data labels
    y_home_tested_data = slow_labels(combined_home_tested_data).values

    home_subject_ids = np.array(['Home_User'] * len(y_home_tested_data))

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


def load_all_home_sessions(home_root, num_eeg_channels = NUM_EEG_CHANNELS, exclude_sessions = ()):
    xs, ys, ids = [], [], []

    for session_directory in sorted(p for p in Path(home_root).iterdir() if p.is_dir()):
        if session_directory.name in exclude_sessions:
            continue

        issue = validate_session_name(session_directory.name)
        if issue:
            print(f"Warning {issue}")

        try:
            x, y, _, _, tasks = create_home_only_dataset(str(session_directory), num_eeg_channels = num_eeg_channels, return_tasks = True)
        except Exception as err:  # If incomplete dataset
            print(f"Skipping session {session_directory.name}: {err}")
            continue
 
        xs.append(x)
        ys.append(y)
        ids.append(np.array([f"{session_directory.name}|{task}" for task in tasks]))
 
    print(f"Loaded {len(xs)} sessions")
 
    return np.vstack(xs), np.concatenate(ys), np.concatenate(ids)

def prepare_home_features(home_root, mlp_path, scaler_path, imputer_path, num_eeg_channels = NUM_EEG_CHANNELS ,exclude_sessions = ()):
    mlp = joblib.load(mlp_path)
    scaler = joblib.load(scaler_path)
    imputer = joblib.load(imputer_path)

    x_home, y_home, ids_home = load_all_home_sessions(home_root, num_eeg_channels, exclude_sessions)
    x_scaled = scaler.transform(imputer.transform(x_home))
    mlp_probabilities = mlp.predict_proba(x_scaled)[:, 1]
    stacked = np.hstack([x_scaled, mlp_probabilities[:, None]])

    return stacked, y_home.astype(int), ids_home

def load_all_home_datasets(home_root=HOME_DATA_ROOT, exclude_sessions=EXCLUDE_SESSIONS, num_eeg_channels=NUM_EEG_CHANNELS):
    xs, ys, subject_ids, event_ids = [], [], [], []
    
    sessions = sorted([p for p in Path(home_root).iterdir() if p.is_dir()])
    
    for session_dir in sessions:
        if session_dir.name in exclude_sessions:
            print(f"Excluding session: {session_dir.name}")
            continue
            
        issue = validate_session_name(session_dir.name)
        if issue:
            print(f"Warning for session {session_dir.name}: {issue}")
            
        try:
            # Process individual session folder
            x, y, _, events = create_home_only_dataset(str(session_dir), num_eeg_channels=num_eeg_channels)
            
            xs.append(x)
            ys.append(y)
            
            # Map group ID (by session or by user based on data_config.GROUP_BY)
            group_id = session_group_id(session_dir.name)
            subject_ids.append(np.array([group_id] * len(y)))
            
            # Offset event IDs so boundaries don't overlap across sessions
            offset = event_ids[-1][-1] + 1 if event_ids else 0
            event_ids.append(events + offset)
            
        except Exception as err:
            print(f"Skipping session {session_dir.name}: {err}")
            continue

    if not xs:
        raise ValueError(f"No valid session directories found in {home_root}")

    # Stack into single unified arrays across all sessions
    x_combined = np.vstack(xs)
    y_combined = np.concatenate(ys)
    ids_combined = np.concatenate(subject_ids)
    events_combined = np.concatenate(event_ids)

    print(f"Successfully loaded {len(xs)} sessions | Total samples: {x_combined.shape[0]}")
    return x_combined, y_combined, ids_combined, events_combined