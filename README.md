# Light-Sensitivity-Machine-Learning-Model

A machine learning pipeline that reads a person's biometric data (EEG, eye-tracking, ECG) while they work, estimates their cognitive load, and adjusts lighting (colour temperature and illuminance) in response.

For the full developer documentation see [`docs/DevGuide.md`](docs/DevGuide.md).

## Setup

Create a virtual environment (Python 3.10 or newer is recommended) and install the dependencies from the project root:

```
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

`data/` and `models/` are not tracked by git (only an empty `.gitkeep` in each, so the folders exist after cloning; if one is missing, run `mkdir -p data models`). Put your recordings under `data/` (see below). Trained model files are written to `models/`.

## Project layout

```
Light-Sensitivity-Machine-Learning-Model/
├── data/                        recordings (not tracked by git)
├── models/                      trained .pkl / .pt files (not tracked by git)
├── docs/DevGuide.md             developer documentation
├── README.md
├── requirements.txt
└── light_ml/
    ├── config.py                    main parameters + session folder-naming checks
    ├── preprocessing/
    │   ├── signal_processing.py     filters, band power, normalisation
    │   └── dataset.py               raw recordings -> feature matrices
    ├── modelling/
    │   ├── mlp.py                   trains the base model, fine-tunes it on a home session
    │   └── lstm.py                  the LSTM and the continuous-learning wrapper
    ├── control/
    │   ├── lighting_control.py      lighting values, state thresholds, rules, manual override
    │   └── calibrate_thresholds.py  suggests state thresholds and checks how far to trust them
    └── live/
        └── pipeline.py              runs the live (or replayed) pipeline and drives the lighting
```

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

- All lowercase (`user`, `test`), with underscores only and no spaces. The check is case-sensitive, so `user_1_...` is flagged.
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
```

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

A change to the channel count, EEG bands or window length needs the models retrained. Lighting values and thresholds do not. After any retraining, rerun `python -m light_ml.control.calibrate_thresholds`, because the model's output scale changes. The full table, including smoothing and online learning settings, is in section 2 of [`docs/DevGuide.md`](docs/DevGuide.md).