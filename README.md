# Light-Sensitivity-Machine-Learning-Model

A machine learning pipeline that reads a person's biometric data (EEG, eye-tracking, ECG) while they work, estimates their cognitive load, and adjusts lighting (colour temperature and illuminance) in response.

For the full developer documentation see [`DevGuide.md`](DevGuide.md).

## Setup

Open `requirements.txt` and run the following command:

```
pip install -r requirements.txt
```

## Project files

| File | Purpose |
|---|---|
| `config.py` | Main parameters (EEG channel count, data folder, which sessions to use) and the session folder-naming checks |
| `lighting_control.py` | Lighting values, state thresholds, rules and manual override handling |
| `data_cleaning.py`, `data_prep.py` | Signal processing and turning raw recordings into features |
| `model_building.py` | Trains the base model and fine-tunes it on a home session |
| `model_lstm_continuous.py` | The LSTM and the continuous-learning wrapper |
| `live_data_pipeline.py` | Runs the live (or replayed) pipeline and drives the lighting |
| `calibrate_thresholds.py` | Suggests state thresholds and checks how far to trust them |

## Data folders and naming

Data lives under `data/`. Each recorded session goes in its own folder under `data/home_tested_data/`, holding that session's four CSV files (BrainFlow EEG, ECG, gaze tracking and N-back summary):

```
data/
└── home_tested_data/
    ├── User_1_23_07_2026_test_1/
    │   └── (the session's four CSV files)
    ├── User_1_24_07_2026_test_2/
    │   └── ...
    └── User_2_01_08_2026_test_1/
        └── ...
```

**Name every session folder:**

```
User_<n>_<DD>_<MM>_<YYYY>_test_<n>
```

| Part | Meaning | Example |
|---|---|---|
| `User_<n>` | Participant number (the same person always keeps the same number) | `User_1` |
| `<DD>_<MM>_<YYYY>` | Recording date, day first | `23_07_2026` |
| `test_<n>` | That participant's test number, counting up | `test_1` |

For example, `User_1_23_07_2026_test_1` is user 1's first test, recorded on 23 July 2026, and `User_1_24_07_2026_test_2` is the same user's second test.

- A capital **U** in `User` and a lowercase `test`, with underscores only and no spaces.
- Every folder name must be unique, and **each recording goes in one folder only**. Copying a recording into several folders inflates every result.

Check your folders at any time with:

```
python config.py
```

It marks each folder `OK` or `WARN` and shows how to rename a date-only name such as `23_07_2026_Test`. After renaming, update `EXCLUDE_SESSIONS`, `REPLAY_SESSION` and `BASE_MODEL_HOME_SESSION` in `config.py` to the new folder names.

## Running

Run these from the project root:

```
python model_building.py            # train the base model
python model_lstm_continuous.py     # train the LSTM across all sessions
python live_data_pipeline.py        # replay a session through the pipeline
python calibrate_thresholds.py      # suggest state thresholds
```

## Changing parameters: what to update

Each parameter lives in one place. Edit it there and nothing else.

| To change… | Edit | In |
|---|---|---|
| Number of EEG channels | `NUM_EEG_CHANNELS` | `config.py` (then retrain everything) |
| Data folder | `HOME_DATA_ROOT` | `config.py` |
| Session replayed, skipped, or used for the base model | `REPLAY_SESSION`, `EXCLUDE_SESSIONS`, `BASE_MODEL_HOME_SESSION` | `config.py` |
| Train/test grouping by session or by user | `GROUP_BY` | `config.py` |
| Lux and CCT limits, rule values, starting lighting | the parameter block at the top | `lighting_control.py` |
| When High_Load and Relaxed trigger | `HIGH_THRESHOLD`, `LOW_THRESHOLD` | `lighting_control.py` |
| How often the lights may change | `CONFIRM_TICKS`, `MIN_DWELL_SECONDS` | `lighting_control.py` |
| How long a manual override pauses automation | `OVERRIDE_SUSPEND_MINUTES` | `lighting_control.py` |

A change to the channel count, EEG bands or window length needs the models retrained. Lighting values and thresholds do not. After any retraining, rerun `python calibrate_thresholds.py`, because the model's output scale changes. The full table, including smoothing and online learning settings, is in section 2 of [`DevGuide.md`](DevGuide.md).