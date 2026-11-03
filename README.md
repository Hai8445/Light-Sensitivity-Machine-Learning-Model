# Light-Sensitivity-Machine-Learning-Model

A machine learning pipeline that reads a person's biometric data (EEG, eye-tracking, ECG) while they work, estimates their cognitive load, and adjusts lighting (colour temperature and illuminance) in response.

The task battery (`DyLiOpt new code.py`) runs the participant through the tasks, records the eye tracker, and streams gaze and N-back events live to the model over LSL. For the full developer documentation see [`DevGuide.md`](DevGuide.md); the live setup is in section 12.

## Setup

Create a virtual environment (Python 3.10 or newer is recommended) and install the dependencies from the project root:

```
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

`data/` and `models/` are not tracked by git (only an empty `.gitkeep` in each, so the folders exist after cloning; if one is missing, run `mkdir -p data models`). Put your recordings under `data/` (see below). Trained model files are written to `models/`.

### Two Python environments

The project is split into two programs that talk to each other over LSL (Lab Streaming Layer), so they can use separate environments:

| Program | Needs | Notes |
|---|---|---|
| `DyLiOpt new code.py` (task battery) | PsychoPy, Tobii Research SDK, pylsl, openpyxl, opencv-python (optional) | PsychoPy and the Tobii SDK often support only older Python versions (3.10 is the safe choice). Check their supported versions before choosing. |
| `light_ml` (models and live pipeline) | the first part of `requirements.txt` (training, plus `pylsl` and `brainflow` for live runs) | NumPy 2.0 or newer is required (`np.trapezoid` is used in `signal_processing.py`). Models saved with one scikit-learn version must be loaded with the same version. |

The second part of `requirements.txt` (PsychoPy, Tobii, openpyxl, opencv) is for the task battery. If `pip install -r requirements.txt` reports a conflict, install that part in its own environment.

`enocean_lighting.py` must sit next to `DyLiOpt new code.py`. Without it the task battery still runs, but luminaire control and logging are disabled.

## Project layout

```
Light-Sensitivity-Machine-Learning-Model/
├── data/                        recordings (not tracked by git)
├── models/                      trained .pkl / .pt files (not tracked by git)
├── DyLiOpt new code.py          task battery: Tobii, N-back etc., LSL markers, gaze and N-back streams
├── enocean_lighting.py          luminaire control over the EnOcean stick (used by DyLiOpt)
├── DevGuide.md                  developer documentation
├── README.md
├── requirements.txt
├── check_imports.py
└── light_ml/
    ├── config.py                    main parameters + session folder-naming checks
    ├── data_preprocessing/
    │   ├── signal_processing.py     filters, band power, normalisation
    │   └── dataset.py               raw recordings -> feature matrices
    ├── modelling/
    │   ├── mlp.py                   trains the base model, fine-tunes it on a home session
    │   └── lstm.py                  the LSTM and the continuous-learning wrapper
    ├── control/
    │   ├── lighting_control.py      lighting values, state thresholds, rules, manual override
    │   └── calibrate_thresholds.py  suggests state thresholds and checks how far to trust them
    └── pipeline/
        ├── live_data_pipeline.py    builds features each second, runs the LSTM, drives the lighting; also replays recorded sessions
        └── live_source.py           live inputs: EEG from BrainFlow, ECG / gaze / N-back from LSL
```

`DyLiOpt new code.py` replaces the old `main.py`.

## Data folders and naming

Data lives under `data/`. Each recorded session goes in its own folder under `data/home_tested_data/`, holding that session's four CSV files (BrainFlow EEG, ECG, gaze tracking and N-back summary):

```
data/
└── home_tested_data/
    ├── user_1_23_07_2026_test_1/
    │   └── (the session's four CSV files)
    ├── user_1_24_07_2026_test_2/
    │   └── ...
    └── user_2_01_08_2026_test_1/
        └── ...
```

The task battery saves its gaze and summary files as `.xlsx`, but the loader reads `.csv` (`*GAZE_TRACKING*.csv` and `*SUMMARY*NBACK_raw*.csv`). Export those sheets to CSV before putting a session into its folder.

**Name every session folder:**

```
user_<n>_<DD>_<MM>_<YYYY>_test_<n>
```

| Part | Meaning | Example |
|---|---|---|
| `user_<n>` | Participant number (the same person always keeps the same number) | `user_1` |
| `<DD>_<MM>_<YYYY>` | Recording date, day first | `23_07_2026` |
| `test_<n>` | That participant's test number, counting up | `test_1` |

For example, `user_1_23_07_2026_test_1` is user 1's first test, recorded on 23 July 2026, and `user_1_24_07_2026_test_2` is the same user's second test.

- All lowercase (`user`, `test`), with underscores only and no spaces. The check is case-sensitive, so `User_1_...` is flagged.
- Every folder name must be unique, and **each recording goes in one folder only**. Copying a recording into several folders inflates every result.

Check your folders at any time with:

```
python -m light_ml.config
```

It marks each folder `OK` or `WARN` and shows how to rename a date-only name such as `23_07_2026_Test`. After renaming, update `EXCLUDE_SESSIONS` and `BASE_MODEL_HOME_SESSION` in `light_ml/config.py` to the new folder names.

## Running

Run these from the project root (not from inside a subfolder):

```
python -m light_ml.modelling.mlp                        # train the base model
python -m light_ml.modelling.lstm                       # train the LSTM across all sessions
python -m light_ml.pipeline.live_data_pipeline          # replay every session except EXCLUDE_SESSIONS
python -m light_ml.pipeline.live_data_pipeline <session_name>   # replay just one session
python -m light_ml.pipeline.live_source                 # live run (set BOARD_ID / BOARD_PARAMS first)
python -m light_ml.pipeline.live_source --list          # list the LSL streams currently visible
python -m light_ml.control.calibrate_thresholds         # suggest state thresholds
python -m light_ml.config                               # check session folder names
python "DyLiOpt new code.py"                            # task battery (in the PsychoPy environment)
```

Always use the `-m` form for `light_ml` modules. Running a file directly fails with `No module named light_ml`.

## Live run

The live run needs the trained models (`models/master_data_*.pkl` and `models/home_lstm.pt`), so train them first with the first two commands above.

### 1. Set the EEG board

At the top of `light_ml/pipeline/live_source.py`:

```python
BOARD_ID = 0                                       # BrainFlow board id
BOARD_PARAMS = {'serial_port': '/dev/cu.usbserial-XXXXXXXX'}
```

| Device | `BOARD_ID` | `BOARD_PARAMS` |
|---|---|---|
| OpenBCI Cyton (USB dongle) | `0` | `{'serial_port': <port>}` |
| OpenBCI Cyton + Daisy (16 channels) | `2` | same as above (also needs `NUM_EEG_CHANNELS = 16` and retrained models) |
| Synthetic test board (no hardware) | `-1` | `{}` (also set `EEG_ROWS_MODE = 'board'`) |

The keys of `BOARD_PARAMS` are set directly on BrainFlow's `BrainFlowInputParams`, so use its attribute names (`serial_port`, `ip_address`, `mac_address` and so on). The serial port is `COM3`-style on Windows, `/dev/ttyUSB0`-style on Linux, and listed by `ls /dev/cu.*` on macOS. Use the board that recorded the training data. Close any other program using the board first (for example the OpenBCI GUI), because only one program can open it.

### 2. Start the programs

1. Start the task battery: `python "DyLiOpt new code.py"`.
2. Check the streams: `python -m light_ml.pipeline.live_source --list`.
3. Start the live pipeline: `python -m light_ml.pipeline.live_source`.

### LSL streams

| Stream | Type | Sent by | Contents |
|---|---|---|---|
| `TriggerStream` | Markers | task battery | numeric event codes |
| `TriggerStreamLabels` | Markers | task battery | `<code>:<label>` text |
| `GazeStream` | Gaze | task battery | gaze x, gaze y, left pupil, right pupil (valid samples only; flows once the eye tracker starts) |
| `NBackEvents` | NBack | task battery | reaction time (ms) of each correct N-back target, corrected the same way as in training; real run only, not practice |
| ECG (type `EKG`) | EKG | your ECG app | one channel of ECG in mV |

EEG does not go through LSL. It is read straight from the board by BrainFlow.

### What to expect

- A status line every 30 seconds, for example `Streams -> EEG: ok | ECG: waiting | Gaze: ok | NBack: ok`. `NBack` only shows `ok` during the N-back task and is allowed 120 seconds of silence before it shows `LOST`.
- About 30 seconds of warm-up with no output, then one line per second with P(high load), the smoothed value, the state, and the lux and CCT.
- N-back labels train the model online. The first label comes after 10 hits (it uses a running median), then a small update happens every 8 labels.
- On Ctrl C the live model is saved to `models/live_lstm_<timestamp>.pt`.

### Limits to be aware of

- The live pipeline updates its lux and CCT values and prints them. It does not yet send anything to the luminaire. `LiveFeaturePipeline` has an `on_output(cct, lux, probability, smoothed, state, changed)` hook for this, which `live_source.py` does not use yet. The EnOcean stick can only be opened by one program at a time, so do not open it from the live pipeline while the task battery is using it.
- ECG is not streamed yet. That channel stays at `waiting` and its values are filled in by the imputer.
- If the board's EEG rows differ from the rows the training loader reads, `live_source.py` prints an `EEG warning` and follows the loader so live data matches training. Check the loader (see section 12 of `DevGuide.md`) rather than the live code.

## Changing parameters: what to update

Each parameter lives in one place. Edit it there and nothing else.

| To change… | Edit | In |
|---|---|---|
| Number of EEG channels | `NUM_EEG_CHANNELS` | `config.py` (then retrain everything) |
| Data folder | `HOME_DATA_ROOT` | `config.py` |
| Sessions skipped, or used for the base model | `EXCLUDE_SESSIONS`, `BASE_MODEL_HOME_SESSION` | `config.py` |
| Train/test grouping by session or by user | `GROUP_BY` | `config.py` |
| Lux and CCT limits, rule values, starting lighting | the parameter block at the top | `lighting_control.py` |
| When High_Load and Relaxed trigger | `HIGH_THRESHOLD`, `LOW_THRESHOLD` | `lighting_control.py` |
| How often the lights may change | `CONFIRM_TICKS`, `MIN_DWELL_SECONDS` | `lighting_control.py` |
| How long a manual override pauses automation | `OVERRIDE_SUSPEND_MINUTES` | `lighting_control.py` |
| EEG board and how its rows are read | `BOARD_ID`, `BOARD_PARAMS`, `EEG_ROWS_MODE` | `live_source.py` |
| LSL stream names, ECG stream and channel | `GAZE_STREAM_NAME`, `NBACK_STREAM_NAME`, `ECG_STREAM_NAME`, `ECG_STREAM_TYPE`, `ECG_CHANNEL` | `live_source.py` (names must match the task battery) |
| Models used by the live run | `MODEL_PATHS` | `live_source.py` |
| Live delay, status interval, stale-stream limits | `LATENCY_SECONDS`, `STATUS_EVERY_SECONDS`, `STALE_AFTER_SECONDS`, `STALE_AFTER_OVERRIDES` | `live_source.py` |

A change to the channel count, EEG bands or window length needs the models retrained. Lighting values and thresholds do not. After any retraining, rerun `python -m light_ml.control.calibrate_thresholds`, because the model's output scale changes. The full table, including smoothing and online learning settings, is in section 2 of [`DevGuide.md`](DevGuide.md).