import os
import sys
import threading
import time
import statistics
from datetime import datetime

BOARD_ID = -1 # -1 if test board, 'COM3' if using Windows, {'serial_port': '/dev/cu.usbserial-XXXXXXXX'} on macOS, '/dev/ttyUSB0' on Linux
BOARD_PARAMS = {}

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
    if BOARD_ID is None:
        sys.exit("Set BOARD_ID and BOARD_PARAMS at the top of live_source.py first")

    from light_ml.config import NUM_EEG_CHANNELS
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

    sources = [
        BrainFlowSource(pipeline.push_eeg_sample, status, BOARD_ID, BOARD_PARAMS, NUM_EEG_CHANNELS, timestamp_columns = BRAINFLOW_TIMESTAMP_COLUMN),
        LslSource('ECG', lambda ts, s: pipeline.push_ecg_sample(ts, float(s[ECG_CHANNEL])), status, offset, name = ECG_STREAM_NAME, stream_type = ECG_STREAM_TYPE),
        LslSource('Gaze', lambda ts, s: pipeline.push_gaze_sample(ts, *[float(v) for v in s[:4]]), status, offset, name = GAZE_STREAM_NAME),
        LslSource('NBack', lambda ts, s: pipeline.push_nback_event(ts, float(s[0])), status, offset, name = NBACK_STREAM_NAME),
    ]

    for source in sources:
        source.start()
    pipeline.start()
    print(f"Running, start the devices and DyLiOpt_new_code.py. Ctrl C to stop \n")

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

        os.makedirs('models', exist_ok = True)
        path = f"models/live_lstm_{datetime.now():%Y%m%d_%H%M%S}.pt"
        learner.save(path)
        print(f"Saved the live model to {path}")

if __name__ == "__main__":
    if '--list' in sys.argv:
        list_streams()
    else:
        run()