# csv writes the decision log
import csv
import os
import sys
import threading
import time
import statistics
from datetime import datetime

# numpy is used by the EEG stream reader
import numpy as np

BOARD_ID = -1 # -1 if test board, 'COM3' if using Windows, {'serial_port': '/dev/cu.usbserial-XXXXXXXX'} on macOS, '/dev/ttyUSB0' on Linux
BOARD_PARAMS = {}

# EEG_SOURCE = 'lsl' reads the training amplifier from an LSL stream (same channels, same order, any rate that is a whole multiple of EEG_FS)
# EEG_SOURCE = 'brainflow' keeps the old BrainFlow board input
EEG_SOURCE = 'lsl'
EEG_STREAM_NAME = None # Set to the stream name from --list, or leave None to find the stream by type
EEG_STREAM_TYPE = 'EEG'
EEG_LSL_SCALE = 1.0 # Multiply the stream values by this to get microvolts (the training data is in microvolts)
EEG_LSL_DROP_INDICES = None # e.g. (30, 31) to drop M1 and M2 by position when the stream has no channel labels

EEG_ROWS_MODE = 'board' # Change to 'loader' if actual board is being used, otherwise 'board'
GAZE_STREAM_NAME = 'GazeStream'
NBACK_STREAM_NAME = 'NBackEvents'

ECG_STREAM_NAME = None
ECG_STREAM_TYPE = 'EKG'
ECG_CHANNEL = 0

LATENCY_SECONDS = 0.3
STATUS_EVERY_SECONDS = 30
STALE_AFTER_SECONDS = 3
STALE_AFTER_OVERRIDES = {'NBack': 120}

MODEL_PATHS = dict(
    mlp_path = 'models/master_data_model.pkl',
    scaler_path = 'models/master_data_scaler.pkl',
    imputer_path = 'models/master_data_imputer.pkl',
    lstm_path = 'models/home_lstm.pt')

class StreamStatus:
    def __init__(self, names):
        self._lock = threading.Lock()
        self._count = {n: 0 for n in names}
        self._last = {n: None for n in names}

    def hit(self, name, n = 1):
        with self._lock:
            self._count[name] +=n 
            self._last[name] = time.time()

    def summary(self):
        now = time.time()
        parts = []
        with self._lock:
            for name in self._count:
                last = self._last[name]
                stale_after = STALE_AFTER_OVERRIDES.get(name, STALE_AFTER_SECONDS)

                if last is None:
                    parts.append(f"{name}: waiting")
                elif now - last > stale_after:
                    parts.append(f"{name}: LOST ({now - last:.0f}s)")
                else:
                    parts.append(f"{name}: ok ({self._count[name]})")

        return ' | '.join(parts)

def lsl_to_unix_offset(samples = 20):
    import pylsl
    offsets = []
    for _ in range(samples):
        offsets.append(time.time() - pylsl.local_clock())
        time.sleep(0.005)

    return statistics.median(offsets)

class LslSource(threading.Thread):
    def __init__(self, label, handler, status, unix_offset, name = None, stream_type = None):
        super().__init__(daemon = True)
        assert name or stream_type, f"[{label}] LslSource needs a stream name or stream type"
        self.label = label
        self.handler = handler
        self.status = status
        self.unix_offset = unix_offset
        self.stream_name, self.stream_type = name, stream_type
        self._stop_flag = threading.Event()

    def stop(self):
        self._stop_flag.set()

    def _resolve(self):
        import pylsl
        while not self._stop_flag.is_set():
            if self.stream_name:
                found = pylsl.resolve_byprop('name', self.stream_name, timeout = 1)
            else:
                found = pylsl.resolve_byprop('type', self.stream_type, timeout = 1)

            if found:
                return found[0]
            time.sleep(1)

        return None

    def run(self):
        import pylsl
        inlet = None
        while not self._stop_flag.is_set():
            if inlet is None:
                info = self._resolve()
                if info is None:
                    return
                inlet = pylsl.StreamInlet(info, max_buflen = 30, processing_flags = pylsl.proc_clocksync | pylsl.proc_dejitter)

                print(f"[{self.label}] connected to LSL stream '{info.name()}'")

            try:
                samples, stamps = inlet.pull_chunk(timeout = 0.2)
            except Exception as err:
                print(f"[{self.label}] stream lost ({type(err).__name__}), searching again")
                inlet = None
                time.sleep(1)
                continue

            for sample, stamp in zip(samples, stamps):
                self.handler(stamp + self.unix_offset, sample)
            if samples:
                self.status.hit(self.label, len(samples))

class EegLslSource(LslSource):
    # Reads the multi channel EEG stream, drops M1 and M2, and reduces the rate to EEG_FS so it matches the training data
    def __init__(self, handler, status, unix_offset, num_channels, target_fs, name = None, stream_type = None):
        super().__init__('EEG', handler, status, unix_offset, name = name, stream_type = stream_type)
        self.num_channels = num_channels
        self.target_fs = target_fs

    @staticmethod
    def _channel_labels(info):
        try:
            channel = info.desc().child('channels').child('channel')
            labels = []
            for _ in range(info.channel_count()):
                labels.append(channel.child_value('label'))
                channel = channel.next_sibling()
        except Exception:
            return None

        return labels if all(labels) else None

    def _select_channels(self, info):
        from light_ml.config import EEG_EXCLUDE_CHANNELS
        count = info.channel_count()
        labels = self._channel_labels(info)

        if labels:
            print(f"[EEG] stream channels, in order: {labels}")
            excluded = {c.upper() for c in EEG_EXCLUDE_CHANNELS}
            keep = [i for i, label in enumerate(labels) if label.strip().upper() not in excluded]
        elif EEG_LSL_DROP_INDICES is not None:
            keep = [i for i in range(count) if i not in EEG_LSL_DROP_INDICES]
        else:
            keep = list(range(count))

        if len(keep) != self.num_channels:
            raise ValueError(f"the stream has {count} channels and {len(keep)} remain after dropping M1 and M2, but NUM_EEG_CHANNELS = {self.num_channels}. "
                             "Set EEG_LSL_DROP_INDICES in live_source.py or check the amplifier stream.")

        return keep

    def run(self):
        import pylsl
        import scipy.signal
        inlet = None
        while not self._stop_flag.is_set():
            if inlet is None:
                info = self._resolve()
                if info is None:
                    return

                inlet = pylsl.StreamInlet(info, max_buflen = 30, processing_flags = pylsl.proc_clocksync | pylsl.proc_dejitter)

                try:
                    # The channel labels are only in the full stream description, not in the one found by the search
                    keep = self._select_channels(inlet.info())
                    rate = info.nominal_srate()
                    factor = int(round(rate / self.target_fs)) if rate else 1
                    if factor < 1 or (rate and abs(rate / factor - self.target_fs) > 0.5):
                        raise ValueError(f"the stream rate is {rate} Hz, which is not a whole multiple of {self.target_fs} Hz")
                except ValueError as err:
                    print(f"[EEG] cannot use stream '{info.name()}': {err}")
                    return

                print(f"[EEG] connected to LSL stream '{info.name()}' ({rate} Hz, {len(keep)} channels kept, every {factor} sample(s) used)")

                sos = None
                zi = None
                if factor > 1:
                    # Low pass just under the new Nyquist before dropping samples, carried across chunks
                    sos = scipy.signal.butter(8, 0.95 * self.target_fs / 2, btype = 'low', fs = rate, output = 'sos')
                    zi = np.zeros((sos.shape[0], 2, len(keep)))
                counter = 0

            try:
                samples, stamps = inlet.pull_chunk(timeout = 0.2)
            except Exception as err:
                print(f"[EEG] stream lost ({type(err).__name__}), searching again")
                inlet = None
                time.sleep(1)
                continue

            if not samples:
                continue

            data = np.asarray(samples, dtype = float)[:, keep] * EEG_LSL_SCALE
            stamps = np.asarray(stamps, dtype = float)

            if factor > 1:
                data, zi = scipy.signal.sosfilt(sos, data, axis = 0, zi = zi)
                picked = (np.arange(counter, counter + len(data)) % factor) == 0
                counter += len(data)
                data, stamps = data[picked], stamps[picked]

            for stamp, row in zip(stamps, data):
                self.handler(float(stamp) + self.unix_offset, row.tolist())
            self.status.hit('EEG', len(data))

class BrainFlowSource(threading.Thread):
    def __init__(self, handler, status, board_id, params, num_channels, mode = EEG_ROWS_MODE, timestamp_columns = None):
        super().__init__(daemon = True)
        self.handler = handler
        self.status = status
        self.board_id = board_id
        self.params = params
        self.num_channels = num_channels
        self.mode = mode
        self.timestamp_columns = timestamp_columns or {}
        self._stop_flag = threading.Event()

    def stop(self):
        self._stop_flag.set()

    def run(self):
        from brainflow.board_shim import BoardShim, BrainFlowInputParams
        params = BrainFlowInputParams()
        for key, value in self.params.items():
            setattr(params, key, value)

        board = BoardShim(self.board_id, params)

        try:
            board.prepare_session()
            board.start_stream()
        except Exception as err:
            print(f"[EEG] could not start the board: {err}")
            return

        board_rows = list(BoardShim.get_eeg_channels(self.board_id))
        board_ts_row = BoardShim.get_timestamp_channel(self.board_id)

        if self.mode == 'loader':
            eeg_rows = list(range(self.num_channels))
            ts_row = self.timestamp_columns.get(self.num_channels, board_ts_row)

            if eeg_rows != board_rows[:self.num_channels] or ts_row != board_ts_row:
                print("EEG warning: the training loader reads rows "
                    f"{eeg_rows} (timestamp {ts_row}) as EEG, but this board's EEG rows are "
                    f"{board_rows} (timestamp {board_ts_row}). Live data follows the loader "
                    "so it matches training. "
                    "Check the loader (instructions in DevGuide.md)")
        else:
            eeg_rows = board_rows[:self.num_channels]
            ts_row = board_ts_row

            if len(board_rows) < self.num_channels:
                print(f"EEG board gives {len(board_rows)} EEG channels but NUM_EEG_CHANNELS = {self.num_channels}")
                board.stop_stream(); board.release_session()
                return

        print(f"EEG streaming from board {self.board_id}: rows {eeg_rows}, timestamp row {ts_row}")

        try:
            while not self._stop_flag.is_set():
                time.sleep(0.05)
                data = board.get_board_data() # drains everything received 

                if data.shape[1] == 0:
                    continue

                if max(eeg_rows + [ts_row]) >= data.shape[0]:
                    print(f"[EEG] board only has {data.shape[0]} rows but rows {eeg_rows} + timestamp row {ts_row} were requested. Stopping EEG.")
                    return

                for j in range(data.shape[1]):
                    self.handler(float(data[ts_row, j]), [float(v) for v in data[eeg_rows, j]])

                self.status.hit('EEG', data.shape[1])
        finally:
            try:
                board.stop_stream()
                board.release_session()
            except Exception:
                pass

def list_streams():
    import pylsl
    streams = pylsl.resolve_streams(wait_time = 2)
    if not streams:
        print(f"No LSL streams found. Start DyLiOpt_new_code.py first")
    for s in streams:
        print(f"name = {s.name()!r:22} type = {s.type()!r:10} channels = {s.channel_count()} "
              f"rate = {s.nominal_srate()} source_id = {s.source_id()!r} host = {s.hostname()}")

def run():
    # BOARD_ID is only needed when the EEG comes from a BrainFlow board
    if EEG_SOURCE == 'brainflow' and BOARD_ID is None:
        sys.exit("Set BOARD_ID and BOARD_PARAMS at the top of live_source.py first")

    # EEG_FS is the rate the EEG stream is reduced to
    from light_ml.config import NUM_EEG_CHANNELS, EEG_FS
    from light_ml.data_preprocessing.dataset import BRAINFLOW_TIMESTAMP_COLUMN
    from light_ml.modelling.lstm import ContinuousLearning
    from light_ml.pipeline.live_data_pipeline import LiveFeaturePipeline

    class DelayedPipeline(LiveFeaturePipeline):
        def _process_tick(self, now, wall_time = None):
            return super()._process_tick(now - LATENCY_SECONDS, wall_time)

    learner = ContinuousLearning(num_eeg_channels = NUM_EEG_CHANNELS, **MODEL_PATHS)
    pipeline = DelayedPipeline(learner, num_eeg_channels = NUM_EEG_CHANNELS, window_size = 1)

    status = StreamStatus(['EEG', 'ECG', 'Gaze', 'NBack'])
    offset = lsl_to_unix_offset()

    # Choose where the EEG comes from
    if EEG_SOURCE == 'lsl':
        eeg_source = EegLslSource(pipeline.push_eeg_sample, status, offset, NUM_EEG_CHANNELS, EEG_FS, name = EEG_STREAM_NAME, stream_type = EEG_STREAM_TYPE)
    else:
        eeg_source = BrainFlowSource(pipeline.push_eeg_sample, status, BOARD_ID, BOARD_PARAMS, NUM_EEG_CHANNELS, timestamp_columns = BRAINFLOW_TIMESTAMP_COLUMN)

    sources = [
        eeg_source,
        LslSource('ECG', lambda ts, s: pipeline.push_ecg_sample(ts, float(s[ECG_CHANNEL])), status, offset, name = ECG_STREAM_NAME, stream_type = ECG_STREAM_TYPE),
        LslSource('Gaze', lambda ts, s: pipeline.push_gaze_sample(ts, *[float(v) for v in s[:4]]), status, offset, name = GAZE_STREAM_NAME),
        LslSource('NBack', lambda ts, s: pipeline.push_nback_event(ts, float(s[0])), status, offset, name = NBACK_STREAM_NAME),
    ]

    # Write every decision to a file so the session can be reviewed afterwards (the luminaire is still set by hand)
    os.makedirs('data', exist_ok = True)
    log_path = f"data/live_decisions_{datetime.now():%Y%m%d_%H%M%S}.csv"
    log_file = open(log_path, 'w', newline = '')
    log_writer = csv.writer(log_file)
    log_writer.writerow(['wall_time', 'cct', 'lux', 'probability', 'smoothed', 'state', 'lighting_changed'])

    def log_decision(cct, lux, probability, smoothed, state, lighting_changed):
        log_writer.writerow([datetime.now().isoformat(), cct, lux, probability, smoothed, state, int(lighting_changed)])
        log_file.flush()

    pipeline.on_output = log_decision
    print(f"Logging decisions to {log_path}")

    # Without luminaire control the pipeline cannot see the light settings, so type "CCT LUX" and press Enter
    # (for example 4000 500) at the start and every time the lighting is changed by hand
    def read_manual_settings():
        for line in sys.stdin:
            parts = line.split()
            try:
                manual_cct, manual_lux = float(parts[0]), float(parts[1])
            except (IndexError, ValueError):
                print("Type the new light setting as: CCT LUX  (for example 4000 500)")
                continue

            pipeline.register_manual_override(time.time(), manual_cct, manual_lux)
            print(f"Manual light setting registered: {manual_cct:.0f} K, {manual_lux:.0f} lux (automatic changes paused)")

    threading.Thread(target = read_manual_settings, daemon = True).start()

    for source in sources:
        source.start()
    pipeline.start()
    print("Running, start the devices and DyLiOpt_new_code.py. Ctrl C to stop")
    print("Type the current light setting as CCT LUX (for example 4000 500) and press Enter, and again after every manual change\n")

    try:
        while True:
            time.sleep(STATUS_EVERY_SECONDS)
            print(f" Streams -> {status.summary()}")
    except KeyboardInterrupt:
        print("\n Stopping")
    finally:
        pipeline.stop()
        for source in sources:
            source.stop()

        for source in sources:
            source.join(timeout = 2)

        # Close the decision log
        log_file.close()
        os.makedirs('models', exist_ok = True)
        path = f"models/live_lstm_{datetime.now():%Y%m%d_%H%M%S}.pt"
        learner.save(path)
        print(f"Saved the live model to {path}")

if __name__ == "__main__":
    if '--list' in sys.argv:
        list_streams()
    else:
        run()