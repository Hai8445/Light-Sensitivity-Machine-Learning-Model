import argparse
import glob
import json
import os
import re
import zipfile
import xml.etree.ElementTree as ET
from fractions import Fraction

import numpy as np
import pandas as pd
import scipy.signal

from light_ml.config import NUM_EEG_CHANNELS, EEG_FS, EEG_EXCLUDE_CHANNELS, RAW_DATA_ROOT, HOME_DATA_ROOT, LABEL_TASK, LABEL_TASKS, ALL_TASKS, QUESTIONNAIRE_TASK_GROUPS, TLX_COLUMNS_BY_GROUP, RATINGS_CSV, LIGHTING_DOC

LONDON = 'Europe/London'
GAZE_COLUMNS = ['gaze_x_norm', 'gaze_y_norm', 'left_pupil_mm', 'right_pupil_mm']
TASK_SHEETS = {'PVT': ('PVT_raw', 'Reaction Time (RT)', False),
               'N-back': ('NBACK_raw', 'Reaction Time (Correct Targets)', True),
               'Stroop': ('STROOP_raw', 'Reaction Time (GO trials)', True)}
BLOCK_RATING_COLUMNS = ['PA_Start', 'NA_Start', 'PA_End', 'NA_End', 'KSS_Start', 'KSS_End', 'VisComfort_Begin', 'VisComfort_End', 'Brightness_Begin', 'Brightness_End', 'Glare_Begin', 'Glare_End', 'Satisfaction_Begin', 'Satisfaction_End', 'Alertness_Begin', 'Alertness_End']
TLX_SUBSCALES = ['MD', 'PD', 'TD', 'PE', 'EF', 'FR']
CONDITION_PREFIXES = (('baseline', 1), ('self', 2), ('preference', 3), ('biodynamic', 4))
WORD = '{http://schemas.openxmlformats.org/wordprocessingml/2006/main}'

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
 
def read_task_windows(timestamps_csv, tasks = ALL_TASKS):
    windows = {}
    for task in tasks:
        try:
            windows[task] = read_task_window(timestamps_csv, task)
        except ValueError:
            print(f"  {os.path.basename(timestamps_csv)} has no recorded {task} task, skipping it")
    if not windows:
        raise ValueError(f"{os.path.basename(timestamps_csv)} has none of the tasks {list(tasks)}")
    return windows

def read_labels(summary_xlsx, windows):
    pieces = []
    for task in LABEL_TASKS:
        if task not in windows or task not in TASK_SHEETS:
            continue
        sheet, column, remove_offset = TASK_SHEETS[task]
        start, end = windows[task]
        table = pd.read_excel(summary_xlsx, sheet_name = sheet, usecols = ['UK Time', column, 'task_time'])
        when = pd.to_datetime(table['UK Time'])
        table = table[(when >= start) & (when < end)]
        reaction = table[column]
        if remove_offset:
            reaction = reaction - table['task_time'] * 1000
        frame = pd.DataFrame({'UK Time': table['UK Time'], 'task': task, 'Reaction Time (Correct Targets)': reaction,
                              'task_start': str(start), 'task_end': str(end)})
        pieces.append(frame[frame['Reaction Time (Correct Targets)'].notna()])
    labels = pd.concat(pieces, ignore_index = True) if pieces else pd.DataFrame()
    if labels.empty:
        raise ValueError("No correct reaction times inside the task windows")
    return labels

def build_task_table(windows, groups = QUESTIONNAIRE_TASK_GROUPS):
    rows = []
    for task, (start, end) in windows.items():
        group = next((index for index, members in enumerate(groups, start = 1) if task in members), None)
        rows.append({'task': task, 'start_uk': str(start), 'end_uk': str(end), 'start_unix': local_to_unix(start),
                     'end_unix': local_to_unix(end), 'questionnaire_group': group})
    return pd.DataFrame(rows)

def condition_number(day, condition_text):
    text = condition_text.lower()
    if 'standard' in text:
        return 1
    if 'vtl' in text or 'biodynamic' in text:
        return 4
    if 'personalised' in text:
        return 2 if day == 1 else 3
    return None

def clean_number(value):
    if value is None or pd.isna(value):
        return None
    return float(value)

def parse_lighting(text):
    lux = re.search(r'(\d+(?:\.\d+)?)\s*lux', text, re.IGNORECASE)
    cct = re.search(r'(\d{4})\s*K\b', text, re.IGNORECASE)
    variable = 'vtl' in text.lower()
    return {'text': text, 'lux': float(lux.group(1)) if lux else None, 'cct': float(cct.group(1)) if cct else None,
            'variable': variable, 'check': (not variable) and (lux is None or cct is None or len(re.findall('lux', text, re.IGNORECASE)) > 1)}

def read_lighting_table(docx_path):
    with zipfile.ZipFile(docx_path) as archive:
        root = ET.fromstring(archive.read('word/document.xml'))
    table = {}
    participant = None
    for row in root.iter(WORD + 'tr'):
        cells = [''.join(node.text or '' for node in cell.iter(WORD + 't')).strip() for cell in row.findall(WORD + 'tc')]
        if len(cells) < 4:
            continue
        match = re.match(r'\s*(\d+)', cells[0])
        if match:
            participant = int(match.group(1))
        condition = re.match(r'\s*(\d)\s*$', cells[2])
        if participant is None or not condition:
            continue
        table[(participant, int(condition.group(1)))] = parse_lighting(cells[3]) if cells[3] not in ('', '-') else None
    return table

def read_ratings(ratings_csv):
    table = pd.read_csv(ratings_csv, encoding = 'cp1252', header = 1)
    table = table[table['Participant_ID'].astype(str).str.match(r'^P\d+')].copy()
    table['participant'] = table['Participant_ID'].str.extract(r'(\d+)')[0].astype(int)
    lowered = table['Condition'].astype(str).str.lower()
    table['condition_number'] = [next((number for prefix, number in CONDITION_PREFIXES if text.startswith(prefix)), None) for text in lowered]
    table = table.dropna(subset = ['condition_number'])
    table['condition_number'] = table['condition_number'].astype(int)
    return table.drop_duplicates(subset = ['participant', 'condition_number']).set_index(['participant', 'condition_number'])

def build_metadata(info, ratings, lighting, groups = QUESTIONNAIRE_TASK_GROUPS, tlx_columns = TLX_COLUMNS_BY_GROUP):
    number = condition_number(info['day'], info['condition'])
    key = (info['participant'], number)
    metadata = {'participant': info['participant'], 'day': info['day'], 'condition_number': number, 'condition': None,
                'lighting': None, 'block': None, 'groups': []}
    if lighting is not None and key in lighting:
        metadata['lighting'] = lighting[key]
    if ratings is not None and key in ratings.index:
        row = ratings.loc[key]
        metadata['condition'] = str(row['Condition'])
        metadata['block'] = {column: clean_number(pd.to_numeric(row[column], errors = 'coerce')) for column in BLOCK_RATING_COLUMNS if column in row.index}
        for index, (members, columns) in enumerate(zip(groups, tlx_columns), start = 1):
            tlx = {}
            for scale in TLX_SUBSCALES + ['Raw']:
                names = [f'RawTLX_T{t}' if scale == 'Raw' else f'TLX_{scale}_T{t}' for t in columns]
                tlx[scale] = clean_number(pd.to_numeric(row.reindex(names), errors = 'coerce').mean())
            metadata['groups'].append({'group': index, 'tasks': list(members), 'tlx_columns': list(columns), 'tlx': tlx})
    return metadata

def load_reference_tables(ratings_csv, lighting_doc):
    ratings = None
    lighting = None
    if ratings_csv and os.path.exists(ratings_csv):
        ratings = read_ratings(ratings_csv)
    else:
        print(f"Ratings file not found at {ratings_csv}, ratings.json will have no questionnaire values")
    if lighting_doc and os.path.exists(lighting_doc):
        lighting = read_lighting_table(lighting_doc)
    else:
        print(f"Lighting document not found at {lighting_doc}, ratings.json will have no lux or colour temperature")
    return ratings, lighting

def build_session(day_dir, info, out_root, tasks = ALL_TASKS, pad_seconds = 10, edf_clock = 'local', overwrite = False, opener = None, ratings = None, lighting = None):
    name = f"user_{info['participant']}_{info['date']}_{info['month']}_{info['year']}_test_{info['session']}"
    out_dir = os.path.join(out_root, name)
    if os.path.exists(os.path.join(out_dir, 'labels.csv')) and not overwrite:
        print(f" {name}: already prepared (use --overwrite to rebuild)")
        return name
 
    prefix = os.path.join(day_dir, info['prefix'])
    windows = read_task_windows(prefix + '_TASK_TIMESTAMPS.csv', tasks)
    first_start = min(start for start, _ in windows.values())
    last_end = max(end for _, end in windows.values())
    t0 = local_to_unix(first_start) - pad_seconds
    t1 = local_to_unix(last_end)
    pad_start = first_start - pd.Timedelta(seconds = pad_seconds)
 
    signals = next((os.path.join(day_dir, d) for d in os.listdir(day_dir) if d.lower() == 'signals' and os.path.isdir(os.path.join(day_dir, d))), None)
    if signals is None:
        raise FileNotFoundError(f"No Signals folder in {day_dir}")
    edfs = glob.glob(os.path.join(signals, '*.edf'))
    ecgs = [p for p in glob.glob(os.path.join(signals, 'ekg-*.csv')) if 'markers' not in os.path.basename(p).lower()]
 
    if not edfs or not ecgs:
        raise FileNotFoundError(f"{signals} needs a .edf file and an ekg file (of csv format)")
 
    eeg, channel_names = read_edf_window(edfs, t0, t1, edf_clock = edf_clock, opener = opener)
    ecg = read_ecg_window(ecgs, t0, t1)
    gaze = read_gaze_window(prefix + '_GAZE_TRACKING.xlsx', pad_start, last_end)
    labels = read_labels(prefix + '_SUMMARY.xlsx', windows)
    task_table = build_task_table(windows)
    metadata = build_metadata(info, ratings, lighting)
 
    os.makedirs(out_dir, exist_ok = True)
    eeg.to_csv(os.path.join(out_dir, 'eeg.csv'), index = False, float_format = '%.4f')
    ecg.to_csv(os.path.join(out_dir, 'ecg.csv'), index = False, float_format = '%.5f')
    gaze.to_csv(os.path.join(out_dir, 'gaze.csv'), index = False)
    labels.to_csv(os.path.join(out_dir, 'labels.csv'), index = False)
    task_table.to_csv(os.path.join(out_dir, 'tasks.csv'), index = False)
    
    with open(os.path.join(out_dir, 'ratings.json'), 'w') as f:
        json.dump(metadata, f, indent = 2)

    with open(os.path.join(out_dir, 'session_info.json'), 'w') as f:
        json.dump(dict(participant = info['participant'], day = info['day'],
                       session = info['session'],
                       condition = info['condition'],
                       block = info['block'],
                       tasks = list(windows),
                       window_start_uk = str(first_start), window_end_uk = str(last_end),
                       pad_seconds = pad_seconds, eeg_fs = EEG_FS, eeg_channels = channel_names,
                       eeg_rows = len(eeg), ecg_rows = len(ecg), gaze_rows = len(gaze),
                       label_rows = {task: int((labels['task'] == task).sum()) for task in windows if task in set(labels['task'])}),
                       f, indent = 2)
 
    counts = ', '.join(f"{task} {int((labels['task'] == task).sum())}" for task in LABEL_TASKS if task in set(labels['task']))
    print(f"  {name}: {info['condition']} block {info['block']} | EEG {len(eeg)} rows, ECG {len(ecg)}, "
          f"gaze {len(gaze)}, labelled events: {counts}")
 
    return name
 
def prepare_all(raw_root = RAW_DATA_ROOT, out_root = HOME_DATA_ROOT, only_participant = None, ratings_csv = RATINGS_CSV, lighting_doc = LIGHTING_DOC, **kwargs):
    made, failed = [], []
    ratings, lighting = load_reference_tables(ratings_csv, lighting_doc)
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
                    made.append(build_session(day_path, info, out_root, ratings = ratings, lighting = lighting, **kwargs))
                except Exception as err:
                    failed.append((filename, str(err)))
                    print(f"  FAILED {filename}: {err}")
    print(f"\n{len(made)} sessions ready in {out_root}, {len(failed)} failed")
    return made, failed
 
 
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description = 'Convert raw participant folders into standard session folders, one per task block')
    parser.add_argument('raw_root', nargs = '?', default = RAW_DATA_ROOT)
    parser.add_argument('--out', default = HOME_DATA_ROOT)
    parser.add_argument('--tasks', nargs = '*', default = list(ALL_TASKS), help = "tasks to cut out of each block, e.g. PVT N-back Stroop Reading")
    parser.add_argument('--pad', type = float, default = 10.0, help = 'seconds kept before the first task starts (filter context)')
    parser.add_argument('--edf-clock', choices = ['local', 'utc'], default = 'local', help = 'how to read the EDF header time; local (UK wall clock) matches the data checked so far')
    parser.add_argument('--ratings', default = RATINGS_CSV)
    parser.add_argument('--lighting', default = LIGHTING_DOC)
    parser.add_argument('--participant', type = int, default = None)
    parser.add_argument('--overwrite', action = 'store_true')
    args = parser.parse_args()
    prepare_all(args.raw_root, args.out, only_participant = args.participant, ratings_csv = args.ratings, lighting_doc = args.lighting,
                tasks = tuple(args.tasks), pad_seconds = args.pad, edf_clock = args.edf_clock, overwrite = args.overwrite)