import time
from datetime import datetime, timedelta
import threading
from collections import deque
import traceback
import os
import sys

import numpy as np
import pandas as pd

from light_ml.data_preprocessing.signal_processing import process_eeg_channels, compute_band_powers
from light_ml.data_preprocessing.dataset import home_eeg_channel_names, load_home_tested_data, validate_session_name
from light_ml.config import NUM_EEG_CHANNELS, HOME_DATA_ROOT, EXCLUDE_SESSIONS, parse_session_name, EEG_FS

from light_ml.modelling.lstm import ContinuousLearning
from light_ml.control.lighting_control import LightingMapper, Classifier, LightingRules, OverrideHandler



class SampleBuffer:
    def __init__(self, max_age_seconds = 5.0):
        self.max_age_seconds = max_age_seconds
        self._samples = deque()
        self._lock = threading.Lock()

    def push(self, timestamp, values):
        with self._lock:
            self._samples.append((timestamp, values))
            cutoff = timestamp - self.max_age_seconds

            while self._samples and self._samples[0][0] < cutoff:
                self._samples.popleft()

    def window(self, start, end):
        with self._lock:
            return [(t, v) for t, v in self._samples if start <= t < end]

class RunningMedianLabeler:
    def __init__(self, min_events = 10):
        self.min_events = min_events
        self.reaction_times = []

    def label(self, reaction_time_ms):
        self.reaction_times.append(reaction_time_ms)

        if len(self.reaction_times) < self.min_events:
            return None
        return int(reaction_time_ms > np.median(self.reaction_times))


class LiveFeaturePipeline:
    def __init__(self, learner,
                mapper = None,
                on_output = None,
                num_eeg_channels = NUM_EEG_CHANNELS,
                window_size = 1,
                eeg_fs = EEG_FS,
                num_seconds_filter = 10,
                state_classifier = None,
                rules = None,
                override_handler = None,
                occupancy_fn = None):
        self.learner = learner
        self.mapper = mapper or LightingMapper()
        self.state_classifier = state_classifier or Classifier()
        self.rules = rules or LightingRules()
        self.override_handler= override_handler or OverrideHandler()
        self.occupancy_fn = occupancy_fn or (lambda: True)
        self.last_smoothed = None
        self.last_state = None
        self.baseline = self.mapper.current()
        self.decision_runtimes = []
        self.num_eeg_channels = num_eeg_channels
        self.window_size = window_size
        self.eeg_fs = eeg_fs
        self.channels = home_eeg_channel_names(num_eeg_channels)

        self.on_output = on_output

        self.filter_context_seconds = num_seconds_filter
        self.eeg_buffer = SampleBuffer(num_seconds_filter)
        self.ecg_buffer = SampleBuffer(max_age_seconds = window_size * 3)
        self.gaze_buffer = SampleBuffer(max_age_seconds = window_size * 3)

        self.labeler = RunningMedianLabeler()
        self._task_labelers = {}
        self._pending_label = None
        self._running = False
        self._thread = None


    def push_eeg_sample(self, timestamp, channel_valuses):
        self.eeg_buffer.push(timestamp, channel_valuses)

    def push_ecg_sample(self, timestamp, ekg_mv):
        self.ecg_buffer.push(timestamp, ekg_mv)

    def push_gaze_sample(self, timestamp, gaze_x, gaze_y, pupil_left, pupil_right):
        self.gaze_buffer.push(timestamp, (gaze_x, gaze_y, pupil_left, pupil_right))

    def push_nback_event(self, timestamp, reaction_time_ms, task = None):
        labeler = self.labeler if task is None else self._task_labelers.setdefault(task, RunningMedianLabeler())
        label = labeler.label(reaction_time_ms)
        if label is not None:
            self._pending_label = label

    def register_manual_override(self, timestamp, manual_cct, manual_lux, wall_time = None):
        wall_time = wall_time or datetime.now()
        self.override_handler.register(timestamp, wall_time, manual_cct, manual_lux, baseline_probability = self.last_smoothed, baseline_state = self.last_state)
        self.mapper.set(manual_cct, manual_lux)
        self.baseline = self.mapper.current()

    def start(self):
        self._running = True
        self._thread = threading.Thread(target = self._run, daemon = True)
        self._thread.start()

    def stop(self):
        self._running = False
        if self._thread is not None:
            self._thread.join()

    def _run(self):
        next_tick = time.time()
        while self._running:
            next_tick += self.window_size

            try:
                self._process_tick(time.time())
            except Exception:
                traceback.print_exc()
            
            sleep_for = next_tick - time.time()
            if sleep_for > 0:
                time.sleep(sleep_for)

    def _process_tick(self, now, wall_time = None):
        wall_time = wall_time or datetime.now()
        window_start = now - self.window_size
        eeg_window = self.eeg_buffer.window(now - self.filter_context_seconds, now)
        ecg_window = self.ecg_buffer.window(window_start, now)
        gaze_window = self.gaze_buffer.window(window_start, now)

        if len(eeg_window) < int(0.5 * self.eeg_fs * self.window_size):
            return None
 
        row = self._build_row(eeg_window, ecg_window, gaze_window, now)
        label, self._pending_label = self._pending_label, None
        result = self.learner.observe(row, label = label)
        if result is None:
            return None # warming up
        
        probability, smoothed = result
        self.last_smoothed = smoothed

        decision_start = time.perf_counter()
        state, state_changed = self.state_classifier.update(smoothed, now)
        self.last_state = state
        suspended = self.override_handler.is_suspended(now)

        lighting_changed = False
        if state_changed and not suspended and self.occupancy_fn():
            baseline_cct, baseline_lux = self.baseline
            action = self.rules.decide(state, baseline_cct, baseline_lux, wall_time, occupancy = True)
            target = action if action is not None else self.mapper.clamp(baseline_cct, baseline_lux)

            if target != self.mapper.current():
                self.mapper.set(*target)
                lighting_changed = True

        self.decision_runtimes.append(time.perf_counter() - decision_start)
        cct, lux = self.mapper.current()

        if label is not None:
            tag = f" Trained on label {label} "
        else:
            tag = ""

        if suspended:
            status = "SUSPENDED (manual override)"
        elif lighting_changed:
            status = "CHANGED"
        else:
            status = "maintained"

        print(f"[{now: .1f} {wall_time:%H:%M}] P(high load) = {probability: .3f}{tag}, smoothed = {smoothed:.3f}, state = {state}, "
                f"illuminance = {lux:.0f} lux | {cct:.0f} K | {status}{tag}")

        if self.on_output is not None:
            self.on_output(cct, lux, probability, smoothed, state, lighting_changed)

        return (probability, smoothed, state, cct, lux, lighting_changed)

    def _build_row(self, eeg_window, ecg_window, gaze_window, now):
        times = np.array([t for t, _ in eeg_window])
        values = np.array([v for _, v in eeg_window], dtype = float)

        eeg_df = pd.DataFrame(values, columns = self.channels)
        eeg_df = process_eeg_channels(eeg_df, eeg_column = self.channels, fs = self.eeg_fs)
        recent = times >= (now - self.window_size)

        row = {}
        for channel in self.channels:
            band_powers = compute_band_powers(eeg_df[f'{channel}_filtered'].values[recent], fs = self.eeg_fs)

            for band, power in band_powers.items():
                row[f'EEG_{channel}_filtered_{band}'] = power

        if ecg_window:
            row['ekg_mv'] = float(np.mean([v for _, v in ecg_window]))
        else:
            row['ekg_mv'] = float('nan')

        if gaze_window:
            xs, ys, pls, prs, = zip(*[v for _, v in gaze_window])
            row['gaze_x_norm'] = float(np.mean(xs))
            row['gaze_y_norm'] = float(np.mean(ys))
            row['left_pupil_mm'] = float(np.mean(pls))
            row['right_pupil_mm'] = float(np.mean(prs))
        else:
            row['gaze_x_norm'] = row['gaze_y_norm'] = row['left_pupil_mm'] = row['right_pupil_mm'] = float('nan')

        return row

def list_replay_sessions(root = HOME_DATA_ROOT, exclude_sessions = EXCLUDE_SESSIONS):
    folders = [d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d))]
    sessions = []
    for name in folders:
        if name in exclude_sessions:
            print(f"Excluding session: {name}")
            continue
        issue = validate_session_name(name)
        if issue:
            print(f"Warning: {issue}")
        sessions.append(name)

    def sort_key(name):
        parsed = parse_session_name(name)
        if parsed is None:
            return (1, 0, '', 0, name)
        
        return (0, parsed['user_number'], parsed['date'].isoformat(), parsed['test_number'], name)

    return sorted(sessions, key = sort_key)

def replay_session(session_path, learner, window_size = 1):
    pipeline = LiveFeaturePipeline(learner, num_eeg_channels = NUM_EEG_CHANNELS, window_size = window_size)
    eeg_df, ecg_df, gaze_df, nback_df = load_home_tested_data(session_path, num_eeg_channels = NUM_EEG_CHANNELS)

    results = []
    eeg_channels = [f'EEG_Channel_{i}' for i in range(NUM_EEG_CHANNELS)]
    t0_datetime = eeg_df['datetime'].min()
    eeg_t = (eeg_df['unix_time'] - eeg_df['unix_time'].iloc[0]).values
    eeg_values = eeg_df[eeg_channels].values
    if 'unix_time' in ecg_df.columns:
        ecg_t = (ecg_df['unix_time'] - eeg_df['unix_time'].iloc[0]).values
    else:
        ecg_t = (ecg_df['lsl_time'] - ecg_df['lsl_time'].min()).values
    ecg_values = ecg_df['ekg_mv'].values
    gaze_t = (gaze_df['datetime'] - t0_datetime).dt.total_seconds().values
    gaze_values = gaze_df[['gaze_x_norm', 'gaze_y_norm', 'left_pupil_mm', 'right_pupil_mm']].values
    nback = nback_df.dropna(subset = ['Reaction Time (Correct Targets)']).sort_values('datetime')
    nback_t = (nback['datetime'] - t0_datetime).dt.total_seconds().values
    nback_values = nback['Reaction Time (Correct Targets)'].values
    nback_tasks = nback['task'].values
 
    i_eeg = i_ecg = i_gaze = i_nback = 0
    for tick in np.arange(window_size, eeg_t[-1], window_size):
        while i_eeg < len(eeg_t) and eeg_t[i_eeg] < tick:
            pipeline.push_eeg_sample(eeg_t[i_eeg], eeg_values[i_eeg])
            i_eeg += 1
        while i_ecg < len(ecg_t) and ecg_t[i_ecg] < tick:
            pipeline.push_ecg_sample(ecg_t[i_ecg], ecg_values[i_ecg])
            i_ecg += 1
        while i_gaze < len(gaze_t) and gaze_t[i_gaze] < tick:
            pipeline.push_gaze_sample(gaze_t[i_gaze], *gaze_values[i_gaze])
            i_gaze += 1
        while i_nback < len(nback_t) and nback_t[i_nback] < tick:
            pipeline.push_nback_event(nback_t[i_nback], nback_values[i_nback], nback_tasks[i_nback])
            i_nback += 1

        result = pipeline._process_tick(tick, wall_time = t0_datetime.to_pydatetime(warn = False) + timedelta(seconds = float(tick)))
        if result is not None:
            results.append(result)

    return results, pipeline

if __name__ == "__main__":
    # If True, it will use previously learnt weights
    # If False, it will use weights learnt from the newly made ANN in model_building.py
    CARRY_LEARNING = True 
    BASE_LSTM_PATH = 'models/home_lstm.pt'
    
    SINGLE_SESSION = None
    if len(sys.argv) > 1:
        SINGLE_SESSION = sys.argv[1]
 
    if SINGLE_SESSION:
        if not os.path.isdir(os.path.join(HOME_DATA_ROOT, SINGLE_SESSION)):
            available = sorted(d for d in os.listdir(HOME_DATA_ROOT) if os.path.isdir(os.path.join(HOME_DATA_ROOT, d)))
            raise FileNotFoundError(f"No folder {SINGLE_SESSION!r} in {HOME_DATA_ROOT}. Available: {available}")
        if SINGLE_SESSION in EXCLUDE_SESSIONS:
            print(f"Note: {SINGLE_SESSION} is in EXCLUDE_SESSIONS.")
        sessions = [SINGLE_SESSION]
    else:
        sessions = list_replay_sessions()
    if not sessions:
        raise ValueError(f"No sessions to replay in {HOME_DATA_ROOT} (after excluding {EXCLUDE_SESSIONS})")
    print(f"Replaying {len(sessions)} sessions: {sessions}")
 
    weights_path = BASE_LSTM_PATH
    summaries = []
    for name in sessions:
        print(f"\n{name}")
        # A fresh learner per session resets its per-session state (running normaliser, window, EMA, replay buffer),
        # using only the public constructor / save API. Only the LSTM weights can carry over.
        learner = ContinuousLearning(mlp_path = 'models/master_data_model.pkl',
                                     scaler_path = 'models/master_data_scaler.pkl',
                                     imputer_path = 'models/master_data_imputer.pkl',
                                     lstm_path = weights_path,
                                     num_eeg_channels = NUM_EEG_CHANNELS)
        try:
            results, pipeline = replay_session(os.path.join(HOME_DATA_ROOT, name), learner)
        except Exception:
            print(f"Skipping session {name}:")
            traceback.print_exc()
            continue
 
        saved_path = f'models/continuous_lstm_{name}.pt'
        learner.save(saved_path)
        if CARRY_LEARNING:
            weights_path = saved_path
 
        changes = sum(1 for r in results if r[5])
        median_ms = 1000 * float(np.median(pipeline.decision_runtimes)) if pipeline.decision_runtimes else float('nan')
        summaries.append((name, len(results), changes, median_ms))
 
    print("\nSummary:")
    for name, n_ticks, changes, median_ms in summaries:
        print(f"{name}: {n_ticks} decisions, {changes} lighting changes, median decision time {median_ms:.2f} ms")