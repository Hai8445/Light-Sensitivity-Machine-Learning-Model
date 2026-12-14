# Light-Sensitivity-Machine-Learning-Model

A machine learning pipeline that reads a person's biometric data (EEG, eye-tracking, ECG) while they work, estimates their cognitive load, and adjusts lighting (colour temperature and illuminance) in response.

The task battery (`DyLiOpt new code.py`) runs the participant through the tasks, records the eye tracker, and streams gaze and N-back events live to the model over LSL. For the full developer documentation see [`DevGuide.md`](DevGuide.md); the live setup is in section 12.

## Setup

Create a virtual environment (Python 3.10 or newer is recommended) and install the dependencies from the project root:

```
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
```

If you use `uv` (`uv venv --python 3.10 .venv`), install with `uv pip install -r requirements.txt` instead. Always check that the terminal is using the environment: `which python` should end in `.venv/bin/python`. A bare `pip` can belong to a different Python and install somewhere else.

`raw_data/`, `data/` and `models/` are not tracked by git (`raw_data/` holds participant names, so never commit it). `data/` and `models/` keep an empty `.gitkeep` so the folders exist after cloning; if one is missing, run `mkdir -p data models`. Put the participant folders from OneDrive in `raw_data/` (see below). Trained model files are written to `models/`.

### Two Python environments

The project is two programs that talk to each other over LSL (Lab Streaming Layer). They can share one environment: PsychoPy 2026.2.5 installed next to NumPy 2.2 on Python 3.10 without a pip conflict. If a conflict does appear, give each its own environment:

| Program | Needs | Notes |
|---|---|---|
| `DyLiOpt new code.py` (task battery) | PsychoPy, Tobii Research SDK, pylsl, openpyxl, opencv-python (optional) | PsychoPy and the Tobii SDK often support only older Python versions (3.10 is the safe choice). Check their supported versions before choosing. |
| `light_ml` (models and live pipeline) | the first part of `requirements.txt` (training, `mne` and `openpyxl` for reading the recordings, plus `pylsl` and `brainflow` for live runs) | NumPy 2.0 or newer is required (`np.trapezoid` is used in `signal_processing.py`). Models saved with one scikit-learn version must be loaded with the same version. |

The second part of `requirements.txt` (PsychoPy, Tobii, openpyxl, opencv) is for the task battery. If `pip install -r requirements.txt` reports a conflict, install that part in its own environment.

`enocean_lighting.py` must sit next to `DyLiOpt new code.py`. Without it the task battery still runs, but luminaire control and logging are disabled.

## Project layout

```
Light-Sensitivity-Machine-Learning-Model/
├── raw_data/                         everything downloaded from OneDrive (not tracked by git)
│   ├── Lighting_Study_Subjective_Ratings_Data.csv                    questionnaire scores        (optional, used)
│   ├── Participant_session_lighting_condition_and_description.docx   lux and CCT per condition   (optional, used)
│   └── Participant 3- William/       only the number after "Participant" is used; the name is ignored
│       ├── Day 1/
│       └── Day 2/
│           ├── Signals/
│           │   ├── 2_P_..._Segment_0.edf          EEG, 30 channels + M1/M2     (used)
│           │   ├── ekg-....csv                    ECG                          (used)
│           │   └── openvibe-..., pulse-..., *-markers.csv, test-....csv        (not used)
│           ├── P3_day_2_S1_C2_Personalised_BlockA_V1_2026-10-20_TASK_TIMESTAMPS.csv   (used)
│           ├── P3_day_2_S1_C2_Personalised_BlockA_V1_2026-10-20_GAZE_TRACKING.xlsx    (used)
│           ├── P3_day_2_S1_C2_Personalised_BlockA_V1_2026-10-20_SUMMARY.xlsx          (used)
│           ├── P3_day_2_S1_C2_Personalised_BlockA_V1_2026-10-20.log                   (not used)
│           └── the same four files again for block B (S2_C3_...)
├── data/                             generated and downloaded data (not tracked by git)
│   ├── home_tested_data/             one folder per task block, written by prepare_sessions.py
│   │   ├── user_3_20_10_2026_test_1/     eeg.csv, ecg.csv, gaze.csv, labels.csv, tasks.csv, ratings.json, session_info.json
│   │   └── user_3_20_10_2026_test_2/
│   └── open_source_data/             CLARE_dataset/, sam_40_dataset/
├── models/                           trained .pkl / .pt files (not tracked by git)
├── DyLiOpt new code.py               task battery
├── enocean_lighting.py               luminaire control (imported by the task battery)
├── DevGuide.md
├── README.md
├── requirements.txt
├── check_imports.py
└── light_ml/
    ├── config.py
    ├── data_preprocessing/
    │   ├── signal_processing.py
    │   ├── dataset.py
    │   └── prepare_sessions.py
    ├── modelling/
    │   ├── mlp.py
    │   └── lstm.py
    ├── control/
    │   ├── lighting_control.py
    │   └── calibrate_thresholds.py
    └── pipeline/
        ├── live_data_pipeline.py
        └── live_source.py
```

`DyLiOpt new code.py` replaces the old `main.py`. If both files are in your folder, keep one so it is clear which is current.

## Data folders and naming

Data moves in two steps:

```
raw_data/  --python -m light_ml.data_preprocessing.prepare_sessions-->  data/home_tested_data/  --> training, replay, calibration
(as downloaded)                                                        (one clean folder per task block)
```

**The two reference files.** The questionnaire scores (`Lighting_Study_Subjective_Ratings_Data.csv`) and the lighting table (`Participant_session_lighting_condition_and_description.docx`) go **directly inside `raw_data/`**, next to the participant folders, not inside a participant folder. The converter looks for them at `RATINGS_CSV` and `LIGHTING_DOC` in `config.py`. If a file is not there under exactly that name, it takes the most recently changed file whose name starts the same way, so `Lighting_Study_Subjective_Ratings_Data_.csv` or `..._Data__1.csv` are found too (Word's temporary `~$` files are ignored). To keep them somewhere else, change those two settings or pass `--ratings <path>` and `--lighting <path>`.

**They do not have to be complete or in step with `raw_data/`.** The two files and the participant folders can be filled in at different times:

- A participant, condition or file that is missing from one side never stops the conversion. A session with no matching ratings or lighting row is still built. Its `ratings.json` just has empty values, with `ratings_found` or `lighting_found` set to `false`.
- If either reference file is missing, unreadable (for example a damaged docx) or empty, the converter says so at the start and carries on without it.
- At the end of every run the converter prints what is out of step: sessions that have no ratings or no lighting entry yet, and ratings or lighting entries for participants whose raw folders have not been prepared yet. (That second list is skipped when you use `--participant`.)
- After you add the missing data, re-run with `--overwrite` to refresh `ratings.json`. Rebuilding is the only way to refresh it, because the converter skips sessions that already exist.

**What `prepare_sessions.py` expects**

- Folders directly under `raw_data/` called `Participant <n>-<anything>` (any capitalisation). Only `<n>` is used.
- Inside each, one folder per day called `Day <d>`. Each day folder needs a `Signals` folder holding the `.edf` file and the `ekg-*.csv` file.
- The block files sit directly in the day folder. Their names must follow `P<n>_day_<d>_S<s>_C<c>_<Condition>_Block<X>_V<v>_<YYYY-MM-DD>_...` (spaces instead of the underscores after `P<n>` and `day` are also accepted). Each block needs its `_TASK_TIMESTAMPS.csv`, `_GAZE_TRACKING.xlsx` and `_SUMMARY.xlsx`.
- A block whose names don't follow the pattern is skipped silently. A block that matches but fails (missing file, wrong channel count, EDF not covering the tasks) prints `FAILED` with the reason and the run continues.

**Participant names never leave `raw_data/`.** Sessions are named by number only, and the lighting docx is read only for participant and condition numbers and the lighting text. Names and comments in it are never read. Keep `raw_data/` out of git (it is in `.gitignore`).

**What it produces.** For each block, `data/home_tested_data/user_<n>_<DD>_<MM>_<YYYY>_test_<S>/` holds:

| File | Content |
|---|---|
| `eeg.csv`, `ecg.csv`, `gaze.csv` | the whole span from 10 s before the first task to the end of the last task (about 84 MB for the EEG) |
| `labels.csv` | one row per labelled reaction time: task, time, value, and the task's start and end |
| `tasks.csv` | each task's start and end, and its questionnaire group |
| `ratings.json` | condition, lux and colour temperature, the block-level ratings, and the NASA-TLX scores per group |
| `session_info.json` | channel names, condition, block letter, tasks and the time window |

`S` is the block's session number from the file name (`S1` is block A, `S2` is block B). M1 and M2 are dropped and the EEG is resampled from 500 Hz to 250 Hz. Re-running skips sessions that already exist (add `--overwrite` to rebuild them), and `--participant <n>` limits a run to one person. `--tasks PVT N-back` limits which tasks are cut out.

**How the labels are made.** All four tasks are cut out of each block, but only three give a reaction time for every trial: PVT, N-back and Stroop. Reading is kept (it is listed in `tasks.csv` and takes part in the questionnaire groups) but has no second-level label, so its seconds are not used for training.

- A second is labelled "slow" when the most recent reaction time is slower than that task's own median in that block. Each task is compared with itself, so the very different reaction-time scales never mix.
- A reaction time is carried forward for at most `LABEL_MAX_GAP_SECONDS` (30 s). Longer gaps, such as the pause in the middle of a Stroop run, stay unlabelled.
- The N-back and Stroop reaction times are the keyboard clock's time since it started, so they hold the true reaction time plus a constant for the whole block. The converter subtracts `task_time * 1000`, which keeps them consistent inside a block. Only compare a reaction time with the same block's median. PVT's values are already true reaction times.
- The LSTM's 10-second windows never run across two tasks, and a session's tasks always stay on the same side of the train and test split.

**Questionnaire timing (an assumption).** The paper forms are treated as filled in after every two tasks, and the lighting condition changed after that. So `config.py` groups the tasks in pairs, and each group gets the mean of two NASA-TLX columns:

| Group | Tasks | TLX columns averaged |
|---|---|---|
| 1 | PVT, N-back | T1 and T2 |
| 2 | Stroop, Reading | T3 and T4 |

If the forms turn out to be one per task, set `QUESTIONNAIRE_TASK_GROUPS = (('PVT',), ('N-back',), ('Stroop',), ('Reading',))` and `TLX_COLUMNS_BY_GROUP = ((1,), (2,), (3,), (4,))`, then re-run with `--overwrite`. PANAS, KSS and the lighting ratings exist only as start and end values for the whole block, so they stay block-level.

**Session folder names** follow `user_<n>_<DD>_<MM>_<YYYY>_test_<n>`:

| Part | Meaning | Example |
|---|---|---|
| `user_<n>` | Participant number (the same person always keeps the same number) | `user_3` |
| `<DD>_<MM>_<YYYY>` | Recording date, day first | `20_10_2026` |
| `test_<n>` | The block's session number | `test_1` |

The names are lowercase with underscores only. Every name must be unique, and each block goes in one folder only (copying a recording into several folders inflates every result).

Check the folders at any time with:

```
python -m light_ml.config
```

It marks each folder `OK` or `WARN`. After preparing sessions, update `EXCLUDE_SESSIONS`, `REPLAY_SESSION` and `BASE_MODEL_HOME_SESSION` in `light_ml/config.py` to names that exist in `data/home_tested_data/`.

**Not yet checked:** the day 1 files. Day 1 has a different protocol, and I have only verified the layout above on a day 2 folder (participant 3). If a day 1 block does not match the file-name pattern, it is skipped; run the converter and read what it prints.

## Running

Run these from the project root (not from inside a subfolder):

```
python -m light_ml.data_preprocessing.prepare_sessions  # raw_data/ -> data/home_tested_data/ (run this first)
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

**Important:** the training EEG now comes from a 30-channel amplifier recorded to EDF, not from a BrainFlow board. `live_source.py` still reads a BrainFlow board, so it will not match the training data until the live EEG comes from the same amplifier. That source (and whether it streams over LSL) is still to be decided. The rest of this section applies to a BrainFlow board.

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
- Live EEG must have the same 30 channels, in the same order, at 250 Hz (`EEG_FS` in `config.py`) as the training sessions, or the model's inputs will not mean the same thing. See section 12 of `DevGuide.md`.

## Changing parameters: what to update

Each parameter lives in one place. Edit it there and nothing else.

| To change… | Edit | In |
|---|---|---|
| Number of EEG channels (after dropping the excluded ones) | `NUM_EEG_CHANNELS` | `config.py` (then re-run `prepare_sessions` and retrain everything) |
| EEG sampling rate the sessions are written at | `EEG_FS` | `config.py` (then re-run `prepare_sessions` and retrain) |
| EEG channels left out (the ear electrodes) | `EEG_EXCLUDE_CHANNELS` | `config.py` |
| Where the raw participant folders are | `RAW_DATA_ROOT` | `config.py` |
| Tasks cut out of each block | `ALL_TASKS` | `config.py` (or `--tasks` on the command line) |
| Tasks that give second-level labels (those with a reaction time per trial) | `LABEL_TASKS` | `config.py` |
| How long a reaction time is carried forward | `LABEL_MAX_GAP_SECONDS` | `config.py` |
| Which tasks each questionnaire covers, and which TLX columns belong to it | `QUESTIONNAIRE_TASK_GROUPS`, `TLX_COLUMNS_BY_GROUP` | `config.py` (then re-run `prepare_sessions --overwrite`) |
| Where the ratings CSV and the lighting docx are | `RATINGS_CSV`, `LIGHTING_DOC` | `config.py` (or `--ratings` / `--lighting`) |
| Where prepared sessions go | `HOME_DATA_ROOT` | `config.py` |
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