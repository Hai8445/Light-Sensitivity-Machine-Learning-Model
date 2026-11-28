import argparse
import glob
import json
import os
import re
from fractions import Fraction

import numpy as np
import pandas as pd
import scipy.signal

from light_ml.config import NUM_EEG_CHANNELS, EEG_FS, EEG_EXCLUDE_CHANNELS, RAW_DATA_ROOT, HOME_DATA_ROOT, LABEL_TASK

LONDON = 'Europe/London'
GAZE_COLUMNS = ['gaze_x_norm', 'gaze_y_norm', 'left_pupil_mm', 'right_pupil_mm']
NBACK_COLUMNS = ['UK Time', 'Target vs Non-target Trial', 'Reaction Time (Correct Targets)', 'task_time', 'ResultType']

_BLOCK_NAME = re.compile(r'^P(\d+)[ _]day[ _](\d+)_S(\d+)_(C\d+_.+?)_Block([A-Za-z])_V(\d+)_(\d{4})-(\d{2})-(\d{2})_TASK_TIMESTAMPS\.csv$',
                         re.IGNORECASE)

# Handles GMT/BST conversion
def local_to_unix(naive_timestamp):
    ts = pd.Timestamp(naive_timestamp).tz_localize(LONDON, ambiguous = True, nonexistent = 'shift_forward')
    return ts.timestamp()

def parse_block_filename(filename):
    match = _BLOCK_NAME.match(filename)
    if not match:
        return None

    pid, day, session, condition, block, version, year, month, date = match.groups()
    prefix = filename[:-len('_TASK_TIMESTAMPS.csv')]
    return dict(participant = int(pid), day = int(day), session = int(session), condition = condition, block = block.upper(), version = int(version), year = year, month = month, date = date, prefix = prefix)

def read_task_window(timestamps_csv, task = LABEL_TASK):
    table = pd.read_csv(timestamps_csv)
    event = table['Event'].astype('str')
    chosen = table[event.str.contains(task, case = False, regex = False)
                   & event.str.contains('recorded task', case=False, regex=False)
                   & ~event.str.contains('pause', case=False, regex=False)]
    starts = chosen[chosen['Phase'] == 'start']['UK Time']
    ends = chosen[chosen['Phase'] == 'end']['UK Time']
    if starts.empty or ends.empty:
        raise ValueError(f"{os.path.basename(timestamps_csv)} has no recorded task start/end rows")
    return pd.Timestamp(starts.iloc[0]), pd.Timestamp(ends.iloc[-1])

def clean_channel_name(name):
    name = name.strip()
    if name.upper().startswith('EEG '):
        name = name[4:]
    return name.split('-')[0].strip()

class _EdfFile:
    def __init__(self, path, edf_clock = 'local'):
        try:
            import mne
        except ImportError as err:
            raise ImportError("pip install mne") from err

        self.raw = mne.io.read_raw_edf(path, preload = False, verbose = 'ERROR')
        self.ch_names = list(self.raw.ch_names)
        self.sfreq = float(self.raw.info['sfreq'])
        self.n_times = int(self.raw.n_times)
        meas = self.raw.info['meas_date']

        if meas is None:
            raise ValueError(f"{path} has no start time in its header")
        if edf_clock == 'utc':
            self.start_unix = meas.timestamp()
        else:
            self.start_unix = local_to_unix(meas.replace(tzinfo = None))

    def get_data(self, picks, start, stop):
        return self.raw.get_data(picks = picks, start = start, stop = stop)

def read_edf_window(edf_paths, t_start_unix, t_end_unix, num_channels = NUM_EEG_CHANNELS, exclude = EEG_EXCLUDE_CHANNELS, fs_out = EEG_FS, edf_clock = 'local', opener = None):
    opener = opener or _EdfFile
    excluded = {c.upper() for c in exclude}
    pieces, channel_names = [], None
 
    for path in sorted(edf_paths):
        edf = opener(path, edf_clock = edf_clock)
        seg_start = edf.start_unix
        seg_end = seg_start + edf.n_times / edf.sfreq
        if seg_end <= t_start_unix or seg_start >= t_end_unix:
            continue
 
        names = [clean_channel_name(n) for n in edf.ch_names]
        keep = [i for i, n in enumerate(names) if n.upper() not in excluded]
 
        if len(keep) != num_channels:
            raise ValueError(f"{os.path.basename(path)} gives {len(keep)} channels after dropping {sorted(excluded)}, "
                         f"but NUM_EEG_CHANNELS = {num_channels}. Channels in the file: {names}")
 
        kept_names = [names[i] for i in keep]
        if channel_names is None:
            channel_names = kept_names
        elif channel_names != kept_names:
            raise ValueError(f"Channel order differes between EDF segment, check ({os.path.basename(path)})")
 
        i0 = max(0, int(np.floor((t_start_unix - seg_start) * edf.sfreq)))
        i1 = min(edf.n_times, int(np.ceil((t_end_unix - seg_start) * edf.sfreq)))
        data = edf.get_data(keep, i0, i1) * 1e6
 
        if abs(edf.sfreq - fs_out) > 1e-6:
            # FIX 10: Fraction has numerator, not enumerator
            ratio = Fraction(fs_out / edf.sfreq).limit_denominator(100)
            data = scipy.signal.resample_poly(data, ratio.numerator, ratio.denominator, axis = 1)
 
        unix = seg_start + i0 / edf.sfreq + np.arange(data.shape[1]) / fs_out
        frame = pd.DataFrame(data.T, columns = [f'EEG_Channel_{i}' for i in range(num_channels)])
        frame.insert(0, 'unix_time', unix)
        pieces.append(frame)
 
    if not pieces:
        raise ValueError("No EDF file covers the task window." 
                         "Segment_n.edf might be missing from Signals")
 
    eeg = pd.concat(pieces, ignore_index = True).sort_values('unix_time').reset_index(drop = True)
    eeg = eeg[(eeg['unix_time'] >= t_start_unix) & (eeg['unix_time'] < t_end_unix)].reset_index(drop = True)
 
    if eeg.empty:
        raise ValueError("EEG window came out empty")
 
    return eeg, channel_names
 
def read_ecg_window(ecg_csvs, t_start_unix, t_end_unix):
    pieces = []
    for path in ecg_csvs:
        table = pd.read_csv(path, usecols = ['timestamp_utc', 'elapsed_seconds', 'ekg_mv'])
        first = pd.Timestamp(table['timestamp_utc'].iloc[0])
        elapsed = table['elapsed_seconds'].to_numpy()
        rate = (len(table) - 1) / (elapsed[-1] - elapsed[0])
        unix = first.timestamp() + np.arange(len(table)) / rate
        frame = pd.DataFrame({'unix_time': unix, 'ekg_mv': table['ekg_mv'].to_numpy()})
        pieces.append(frame[(frame['unix_time'] >= t_start_unix) & (frame['unix_time'] < t_end_unix)])
    ecg = pd.concat(pieces, ignore_index = True).sort_values('unix_time').reset_index(drop = True)
    if ecg.empty:
        raise ValueError("No ECG samples inside the task window")
    return ecg
 
def read_gaze_window(gaze_xlsx, win_start, win_end):
    book = pd.ExcelFile(gaze_xlsx)
    sheet = 'Continuous_Gaze_Stream' if 'Continuous_Gaze_Stream' in book.sheet_names else book.sheet_names[0]
    table = book.parse(sheet, usecols = ['UK Time'] + GAZE_COLUMNS)
    when = pd.to_datetime(table['UK Time'])
    table = table[(when >= win_start) & (when < win_end)].reset_index(drop = True)
    if table.empty:
        raise ValueError("No gaze samples inside the task window")
    return table
 
def read_nback_window(summary_xlsx, win_start, win_end):
    table = pd.read_excel(summary_xlsx, sheet_name = 'NBACK_raw', usecols = NBACK_COLUMNS)
    when = pd.to_datetime(table['UK Time'])
    table = table[(when >= win_start) & (when < win_end)].reset_index(drop = True)
    if table['Reaction Time (Correct Targets)'].notna().sum() == 0:
        raise ValueError("No correct. target reaction times inside the task window")
    return table
 
def build_session(day_dir, info, out_root, task = LABEL_TASK, pad_seconds = 10, edf_clock = 'local', overwrite = False, opener = None):
    name = f"user_{info['participant']}_{info['date']}_{info['month']}_{info['year']}_test_{info['session']}"
    out_dir = os.path.join(out_root, name)
    if os.path.exists(os.path.join(out_dir, 'eeg.csv')) and not overwrite:
        print(f" {name}: already prepared (use --overwrite to rebuild)")
        return name
 
    prefix = os.path.join(day_dir, info['prefix'])
    window_start, window_end = read_task_window(prefix + '_TASK_TIMESTAMPS.csv', task)
    t0 = local_to_unix(window_start) - pad_seconds
    t1 = local_to_unix(window_end)
    pad_start = window_start - pd.Timedelta(seconds = pad_seconds)
 
    signals = next((os.path.join(day_dir, d) for d in os.listdir(day_dir) if d.lower() == 'signals' and os.path.isdir(os.path.join(day_dir, d))), None)
    if signals is None:
        raise FileNotFoundError(f"No Signals folder in {day_dir}")
    edfs = glob.glob(os.path.join(signals, '*.edf'))
    ecgs = [p for p in glob.glob(os.path.join(signals, 'ekg-*.csv')) if 'markers' not in os.path.basename(p).lower()]
 
    if not edfs or not ecgs:
        raise FileNotFoundError(f"{signals} needs a .edf file and an ekg file (of csv format)")
 
    eeg, channel_names = read_edf_window(edfs, t0, t1, edf_clock = edf_clock, opener = opener)
    ecg = read_ecg_window(ecgs, t0, t1)
    gaze = read_gaze_window(prefix + '_GAZE_TRACKING.xlsx', pad_start, window_end)
    nback = read_nback_window(prefix + '_SUMMARY.xlsx', window_start, window_end)
 
    os.makedirs(out_dir, exist_ok = True)
    eeg.to_csv(os.path.join(out_dir, 'eeg.csv'), index = False, float_format = '%.4f')
    ecg.to_csv(os.path.join(out_dir, 'ecg.csv'), index = False, float_format = '%.5f')
    gaze.to_csv(os.path.join(out_dir, 'gaze.csv'), index = False)
    nback.to_csv(os.path.join(out_dir, 'nback.csv'), index = False)
    
    with open(os.path.join(out_dir, 'session_info.json'), 'w') as f:
        json.dump(dict(participant = info['participant'], day = info['day'],
                       session = info['session'],
                       condition = info['condition'],
                       block = info['block'],
                       task = task,
                       window_start_uk = str(window_start), window_end_uk = str(window_end),
                       pad_seconds = pad_seconds, eeg_fs = EEG_FS, eeg_channels = channel_names,
                       eeg_rows = len(eeg), ecg_rows = len(ecg), gaze_rows = len(gaze), nback_rows = len(nback)),
                       f, indent = 2)
 
    hits = int(nback['Reaction Time (Correct Targets)'].notna().sum())
    print(f"  {name}: {info['condition']} block {info['block']} | EEG {len(eeg)} rows, ECG {len(ecg)}, "
          f"gaze {len(gaze)}, {hits} labelled hits")
 
    return name
 
def prepare_all(raw_root = RAW_DATA_ROOT, out_root = HOME_DATA_ROOT, only_participant = None, **kwargs):
    made, failed = [], []
    for participant_dir in sorted(os.listdir(raw_root)):
        match = re.match(r'^participant\s*(\d+)', participant_dir, re.IGNORECASE)
        full = os.path.join(raw_root, participant_dir)
        if not match or not os.path.isdir(full):
            continue
        number = int(match.group(1))
        if only_participant is not None and number != only_participant:
            continue
        print(f"Participant {number}")
        for day_dir in sorted(os.listdir(full)):
            day_path = os.path.join(full, day_dir)
            if not (re.match(r'^day\s*\d+', day_dir, re.IGNORECASE) and os.path.isdir(day_path)):
                continue
            for filename in sorted(os.listdir(day_path)):
                info = parse_block_filename(filename)
                if info is None:
                    continue
                if info['participant'] != number:
                    print(f"  WARN {filename}: file says participant {info['participant']} but the folder is {number}; skipping")
                    continue
                try:
                    made.append(build_session(day_path, info, out_root, **kwargs))
                except Exception as err:
                    failed.append((filename, str(err)))
                    print(f"  FAILED {filename}: {err}")
    print(f"\n{len(made)} sessions ready in {out_root}, {len(failed)} failed")
    return made, failed
 
 
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description = 'Convert raw participant folders into standard session folders, one per task block')
    parser.add_argument('raw_root', nargs = '?', default = RAW_DATA_ROOT)
    parser.add_argument('--out', default = HOME_DATA_ROOT)
    parser.add_argument('--task', default = LABEL_TASK, help = "task used for labels, e.g. 'N-back'")
    parser.add_argument('--pad', type = float, default = 10.0, help = 'seconds kept before the task starts (filter context)')
    parser.add_argument('--edf-clock', choices = ['local', 'utc'], default = 'local', help = 'how to read the EDF header time; local (UK wall clock) matches the data checked so far')
    parser.add_argument('--participant', type = int, default = None)
    parser.add_argument('--overwrite', action = 'store_true')
    args = parser.parse_args()
    prepare_all(args.raw_root, args.out, only_participant = args.participant, task = args.task,
                pad_seconds = args.pad, edf_clock = args.edf_clock, overwrite = args.overwrite)