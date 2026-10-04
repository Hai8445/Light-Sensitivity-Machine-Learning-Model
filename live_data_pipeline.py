import time
import threading
from collections import deque

import numpy as np
import pandas as pd

from data_cleaning.data_cleaning import process_eeg_channels, compute_band_powers
from data_cleaning.data_prep import home_eeg_channel_names, load_home_tested_data

from model_lstm_continuous import ContinuousLearning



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

class LiveFeaturePipeline:
    def __init__(self, learner, num_eeg_channels = 8, window_size = 1, eeg_fs = 256.1):
        self.learner = learner
        self.num_eeg_channels = num_eeg_channels
        self.window_size = window_size
        self.eeg_fs = eeg_fs
        self.channels = home_eeg_channel_names(num_eeg_channels)

        self.eeg_buffer = SampleBuffer(max_age_seconds = window_size * 3)
        self.ecg_buffer = SampleBuffer(max_age_seconds = window_size * 3)
        self.gaze_buffer = SampleBuffer(max_age_seconds = window_size * 3)

        self._last_reaction_time = None
        self._last_label_seen_at = None
        self._running = False
        self._thread = None

    def push_eeg_sample(self, timestamp, channel_valuses):
        self.eeg_buffer.push(timestamp, channel_valuses)

    def push_ecg_sample(self, timestamp, ekg_mv):
        self.ecg_buffer.push(timestamp, ekg_mv)

    def push_gaze_sample(self, timestamp, gaze_x, gaze_y, pupil_left, pupil_right):
        self.gaze_buffer(timestamp, (gaze_x, gaze_y, pupil_left, pupil_right))

    def push_nback_event(self, timestamp, reaction_time_ms):
        self._last_reaction_time = reaction_time_ms
        self._last_label_seen_at = timestamp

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
            self._process_tick(time.time())
            sleep_for = next_tick - time.time()

            if sleep_for > 0:
                time.sleep(sleep_for)

    def _process_tick(self, now):
        window_start = now - self.window_size
        eeg_window = self.eeg_buffer.window(window_start, now)
        ecg_window = self.ecg_buffer.window(window_start, now)
        gaze_window = self.gaze_buffer.window(window_start, now)

        if not eeg_window:
            return

        row = self._build_row(eeg_window, ecg_window, gaze_window)
        label = None
        if self._last_label_seen_at is not None and self._last_label_seen_at >= window_start:
            label = int(self._last_reaction_time > self.learner.median_reaction_time)

        prediction = self.learner.observer(row, label = label)
        tag = (f"[{now: .1f}] P(high load) = {prediction: .3f}{tag}")

    def _build_row(self, eeg_window, ecg_window, gaze_window):
        eeg_df = pd.DataFrame([values for _, values in eeg_window], columns = self.channels)
        eeg_df = process_eeg_channels(eeg_df, eeg_column = self.channels, fs = self.eeg_fs)

        row = {}
        for channel in self.channels:
            band_powers = compute_band_powers(eeg_df[f'{channel}_filtered'].values, fs = self.eeg_fs)
        for band, power in band_powers.items():
            power = row[f'EEG_{channel}_filtered'].values

        if ecg_window:
            row['ekg_mv'] = float(np.mean([v for _, v in ecg_window]))
        else:
            row['ekg_mv'] = float('nan')

        if gaze_window:
            xs, ys, pls, prs, = zip(*[v for _v, v in gaze_window])
            row['gaze_x_norm'] = float(np.mean(xs))
            row['gaze_y_norm'] = float(np.mean(ys))
            row['left_pupil_mm'] = float(np.mean(pls))
            row['right_pupil_mm'] = float(np.mean(prs))
        else:
            row['gaze_x_norm'] = row['gaze_y_norm'] = row['left_pupil_mm'] = float('nan')

        return row

if __name__ == "__main__":
    home_tested_datapath = 'data/home_tested_data/23_07_2026_Test'
    speed = 10

    eeg_df, ecg_df, gaze_df, nback_df = load_home_tested_data(home_tested_datapath)
    median_reaction_time = nback_df['Reaction Time (Correct Targets)'].median()

    learner = ContinuousLearning(mlp_path = 'models/fine_tuned_model.pkl', scaler_path = 'models/master_data_scaler.pkl', imputer_path = 'model/master_data_imputer', median_reaction_time = median_reaction_time, num_eeg_channels = 8)
    pipeline = LiveFeaturePipeline(learner, num_eeg_channels = 8, window_size = 1)
    pipeline.start()

    t0 = time.time()
    eeg_channels = [f'EEG_Channel_{i}' for i in range (8)]
    eeg_t0 = eeg_df['unix_time'].iloc[0]

    for _, r in eeg_df.iterrows():
        delay = (r['unix_time'] - eeg_t0) / speed
        target = t0 + delay
        if target > time.time():
            time.sleep(target - time.time())
            pipeline.push_eeg_sample(time.time(), [r[c] for c in eeg_channels])

    for _, r in ecg_df.iterrows():
        pipeline.push_ecg_sample(time.time(), r['ekg_mv'])

    for _, r in gaze_df.iterrows():
        pipeline.push_gaze_sample(time.time(), r['gaze_x_norm'], r['gaze_y_norm'], r['left_pupil_mm'], r['right_pupil_mm'])

    for _, r in nback_df.dropna(subset = ['reaction Time (Correct Targets)']).iterrows():
        pipeline.push_nback_event(time.time(), r['Reaction Time (Correct Targets)'])

    time.sleep(2 * pipeline.window_size)
    pipeline.stop()
    learner.save('models/continuous_lstm.pt')