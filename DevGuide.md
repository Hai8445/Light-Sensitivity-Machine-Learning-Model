# Developer Guide — Light Sensitivity ML Pipeline

This covers what you need to know to extend or modify this codebase: changing
parameters, adding features, changing the EEG channel count, adding more
home-tested sessions, and how the classical-ML, LSTM and lighting-control
pieces fit together.

It documents the code as it currently stands, including things that are still
open or assumed — those are called out explicitly (see §11).

## 1. Project layout and file map

The models and live pipeline live in the `light_ml` package. The task battery
(`DyLiOpt new code.py`, which replaced `main.py`) sits at the project root and
talks to the package only through LSL and the saved files (§12). Raw recordings
live in `raw_data/` and are converted into clean per-block sessions by
`prepare_sessions.py` (§6). Run everything
in `light_ml` **from the project root** with `python -m ...` (never from inside a subfolder): the imports look
like `from light_ml.config import NUM_EEG_CHANNELS`, and paths such as `data/`
and `models/` are relative to the root.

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

The rest of this guide refers to files by their short name (`config.py`,
`dataset.py`, ...); the table gives the location of each inside `light_ml/`.

| File | Location in `light_ml/` | What it's for |
|---|---|---|
| `config.py` | `config.py` | **Project parameters you are most likely to change** (EEG channel count, data folder, which sessions to use) and the session folder-naming helpers. Run `python -m light_ml.config` to check your session folder names. |
| `lighting_control.py` | `control/` | The lighting side: the spec's lighting values (lux/CCT limits and rule values), state detection (`Classifier`, also available as `StateClassifier`), the spec rules (`LightingRules`), the set-point holder (`LightingMapper`) and manual override handling (`OverrideHandler`). The parameter block at the top is where the lighting values are edited. |
| `signal_processing.py` | `data_preprocessing/` | Low-level signal processing: filters (bandpass/lowpass/highpass/notch), Welch's-method band power, z-score normalization. No knowledge of "subjects" or "features" — just signal math. |
| `dataset.py` | `data_preprocessing/` | Turning data into feature matrices: loading CLARE and the prepared home sessions (`eeg.csv`, `ecg.csv`, `gaze.csv`, `labels.csv`), the feature-extractor system, and the dataset-builder functions (`create_main_dataset`, `create_home_only_dataset`, `create_clare_dataset`). |
| `prepare_sessions.py` | `data_preprocessing/` | Converts the raw participant folders in `raw_data/` (EDF EEG, ECG csv, gaze and summary xlsx, task timestamps) into one clean session folder per task block under `data/home_tested_data/` (§6). Run it before training. |
| `mlp.py` | `modelling/` | Training and fine-tuning the classical (scikit-learn `MLPClassifier`) model. Entry points: `open_source_data_ml_model` (train the base model on CLARE + home data), `transfer_learning_home_data` (fine-tune the base model on one home session). |
| `lstm.py` | `modelling/` | The LSTM that sits on top of the MLP for continuous/streaming use — takes a window of recent per-second predictions and models how load changes over time. Also has the batch trainer (`train_home_lstm`) for training it across many home sessions at once. |
| `live_data_pipeline.py` | `pipeline/` | Wires live (or replayed) sensor data into `ContinuousLearning`, one tick at a time, then turns the smoothed output into a lighting state and set-point using `lighting_control.py`. Its `__main__` replays recorded sessions. |
| `live_source.py` | `pipeline/` | The live inputs: EEG from the board through BrainFlow, and ECG, gaze and N-back events from LSL streams. It feeds `live_data_pipeline.py` (§12). Run it with `python -m light_ml.pipeline.live_source`. |
| `calibrate_thresholds.py` | `control/` | Replays the home sessions and suggests the state thresholds, with a confidence check (see §8). |

### Running

```
python -m light_ml.data_preprocessing.prepare_sessions   # raw_data/ -> data/home_tested_data/ (run first, §6)
python -m light_ml.modelling.mlp                  # train the base model
python -m light_ml.modelling.lstm                 # train the LSTM across all sessions
python -m light_ml.pipeline.live_data_pipeline    # replay every non-excluded session
python -m light_ml.pipeline.live_data_pipeline <session_name>   # replay just one session
python -m light_ml.pipeline.live_source           # live run (set BOARD_ID / BOARD_PARAMS first, §12)
python -m light_ml.pipeline.live_source --list    # list the LSL streams currently visible
python -m light_ml.control.calibrate_thresholds   # suggest state thresholds
python -m light_ml.config                         # check session folder names
python "DyLiOpt new code.py"                      # task battery (PsychoPy environment)
```

### Adding a new module

Put it in the subpackage that matches its job (signal maths and feature
building in `data_preprocessing/`, models in `modelling/`, lighting logic in
`control/`, streaming and live-input code in `pipeline/`) and import it with the
full path, e.g.
`from light_ml.data_preprocessing.dataset import all_feature_columns`. A new
subpackage needs an empty `__init__.py`.

## 2. What to update

**If you want to change a parameter, this is where it lives.** Edit it in the one
place listed; nothing else needs touching.

| I want to change… | Edit this | In this file | Then |
|---|---|---|---|
| Number of EEG channels (after dropping `EEG_EXCLUDE_CHANNELS`) | `NUM_EEG_CHANNELS` | `config.py` | Re-run `prepare_sessions.py` and **retrain everything** (§4). |
| EEG sampling rate of the prepared sessions | `EEG_FS` | `config.py` | Re-run `prepare_sessions.py` and retrain. The live path reads the same value. |
| EEG channels dropped (the ear electrodes) | `EEG_EXCLUDE_CHANNELS` | `config.py` | Re-run `prepare_sessions.py` (it stops with the channel list if the count no longer matches `NUM_EEG_CHANNELS`). |
| Folder holding the raw participant folders | `RAW_DATA_ROOT` | `config.py` | Nothing. |
| Tasks cut out of each block | `ALL_TASKS` (or `--tasks`) | `config.py` | Re-run `prepare_sessions.py --overwrite` and retrain. |
| Tasks that give second-level labels | `LABEL_TASKS` | `config.py` | Re-run `prepare_sessions.py --overwrite` and retrain. |
| How long a reaction time is carried forward | `LABEL_MAX_GAP_SECONDS` | `config.py` | Retrain. |
| Which tasks each questionnaire covers, and its TLX columns | `QUESTIONNAIRE_TASK_GROUPS`, `TLX_COLUMNS_BY_GROUP` | `config.py` | Re-run `prepare_sessions.py --overwrite`. Models are not affected. |
| Where the ratings CSV and the lighting docx are | `RATINGS_CSV`, `LIGHTING_DOC` (or `--ratings`, `--lighting`) | `config.py` | Re-run `prepare_sessions.py --overwrite` to refresh `ratings.json`. |
| Seconds kept before the task starts (filter context) | `--pad` | `prepare_sessions.py` command line | Re-run with `--overwrite`. |
| Folder that holds the prepared sessions | `HOME_DATA_ROOT` | `config.py` | Nothing. |
| Which sessions the replay runs | `EXCLUDE_SESSIONS` (skipped), or pass one folder name: `python -m light_ml.pipeline.live_data_pipeline <session_name>` | `config.py` / command line | Nothing. `REPLAY_SESSION` is still defined in `config.py`, but `live_data_pipeline.py` no longer reads it. |
| Sessions the LSTM trainer skips | `EXCLUDE_SESSIONS` | `config.py` | Retrain the LSTM. |
| Home session used to train the base model | `BASE_MODEL_HOME_SESSION` | `config.py` | Retrain the base model. |
| How train/test is split for the LSTM | `GROUP_BY` (`'session'` or `'user'`) | `config.py` | Retrain the LSTM. `'user'` needs at least 2 users (§6). |
| Lux and CCT limits | `LUX_MIN`, `LUX_MAX`, `CCT_MIN`, `CCT_MAX` | `lighting_control.py` (top block) | Nothing. |
| Rule values (High_Load CCT, Fatigue +15%, Relaxed 3000 K / −20% / after 15:00) | `HIGH_LOAD_CCT_THRESHOLD`, `HIGH_LOAD_CCT_TARGET`, `FATIGUE_LUX_INCREASE`, `RELAX_CCT`, `RELAX_LUX_DECREASE`, `RELAX_AFTER` | `lighting_control.py` (top block) | Nothing. |
| Starting lighting (the baseline) | `DEFAULT_CCT`, `DEFAULT_LUX` | `lighting_control.py` (top block) | Nothing. |
| How long a manual override pauses automation | `OVERRIDE_SUSPEND_MINUTES` | `lighting_control.py` (top block) | Nothing. |
| When High_Load / Relaxed trigger | `HIGH_THRESHOLD`, `LOW_THRESHOLD`, `MARGIN` | `lighting_control.py` (top block) | Rerun `calibrate_thresholds.py` after any retraining (§8). `LOW_THRESHOLD = 0.0` switches Relaxed off. |
| How often the lights may change | `CONFIRM_TICKS`, `MIN_DWELL_SECONDS` | `lighting_control.py` (top block) | Nothing. |
| How much the probability is smoothed | `ema_alpha` (default `0.2`) | `ContinuousLearning(...)` in `lstm.py` | Nothing. |
| LSTM window length | `WINDOW_LEN` | `lstm.py` | Retrain the LSTM. |
| Online learning speed | `learning_rate`, `update_every`, `replay_size` | `ContinuousLearning(...)` in `lstm.py` | Nothing. |
| Where occupancy comes from | `occupancy_fn` | `LiveFeaturePipeline(...)` in `live_data_pipeline.py` | Nothing. Defaults to "always occupied". |
| EEG frequency bands | `EEG_BANDS` | `dataset.py` | **Retrain everything** (§5). |
| EEG board for live runs | `BOARD_ID`, `BOARD_PARAMS` | `live_source.py` (top) | Nothing. The training EEG is from a 30-channel EDF amplifier, so a BrainFlow board will not match it (§12). |
| How live EEG rows are read | `EEG_ROWS_MODE` (`'loader'` or anything else for the board's own rows) | `live_source.py` (top) | Nothing. Only meaningful for a BrainFlow board (§12). |
| LSL stream names, ECG stream and channel | `GAZE_STREAM_NAME`, `NBACK_STREAM_NAME`, `ECG_STREAM_NAME`, `ECG_STREAM_TYPE`, `ECG_CHANNEL` | `live_source.py` (top) | Names must match what the task battery publishes. |
| Models the live run loads | `MODEL_PATHS` | `live_source.py` (top) | Nothing. |
| Live delay, status line, stale-stream limits | `LATENCY_SECONDS`, `STATUS_EVERY_SECONDS`, `STALE_AFTER_SECONDS`, `STALE_AFTER_OVERRIDES` | `live_source.py` (top) | Nothing. |

**What needs retraining after a change:** anything that changes the *inputs* a saved
model was trained on — the channel count, the EEG bands, the feature extractors, or
the window length. Lighting values, thresholds, dwell times and smoothing do not need
retraining, they only act on the model's output.

## 3. The modular feature system

Every feature your model ever sees is built by a small extractor function
that takes one row of aggregated (per-second) signal data and returns a
`{feature_name: value}` dict:

```python
def extract_eeg_features(row, channels, prefix, bands = EEG_BANDS):
    features = {}
    for channel in channels:
        for band in bands:
            features[f'{prefix}_{channel}_{band}'] = row.get(f'EEG_{channel}_filtered_{band}', np.nan)
    return features

def extract_gaze_features(row, x_col, y_col, left_pupil_col, right_pupil_col): ...
def extract_ecg_features(row, col): ...
def extract_eda_features(row, col): ...
```

Each data source (CLARE, home-tested) has a row-builder that combines these:

```python
def build_clare_feature_row(row): ...   # EEG (4 channels: TP9/AF7/AF8/TP10), gaze, EDA, ECG
def build_home_feature_row(row, channels): ...  # EEG (your device's channels), gaze, ECG — no EDA sensor at home
```

`all_feature_columns(home_channels)` derives the **full set of columns either
source can produce** by calling both row-builders on an empty row and taking
the union of their keys — it is never a hand-maintained list, so it can't
fall out of sync with what the extractors actually output.

**Why this matters:** CLARE and home-tested data don't have the same
signals (CLARE has 4 EEG channels + EDA; home has your headset's channels, no
EDA). When you build a dataframe from a list of these dicts and `reindex`
onto `all_feature_columns(...)`, any column a given row's source doesn't
produce comes out as `NaN` automatically — this is what feeds the
`SimpleImputer` downstream. You never hand-count placeholder blocks.

### Adding a feature

Add one line to the relevant extractor. Example — adding a 6th EEG band:

```python
EEG_BANDS = ['delta', 'theta', 'alpha', 'beta', 'gamma', 'high_gamma']  # was 5 bands
```

That's it. `extract_eeg_features` already loops over whatever's in
`EEG_BANDS`, `all_feature_columns` picks up the new column automatically,
and both `build_clare_feature_row`/`build_home_feature_row` produce it for
every row without any other change. (You will need to retrain — see §5.)

### Adding a whole new signal (e.g. a respiration sensor)

1. Write `extract_respiration_features(row, col)` in `dataset.py`,
   following the existing extractor pattern.
2. Call it from whichever `build_*_feature_row` function(s) have that
   sensor. If only one source has it, the other side gets `NaN` for it
   automatically — no extra code needed.
3. Make sure the raw data loader (`load_home_tested_data` /
   `load_clare_dataset`) actually produces the column the extractor reads
   from (e.g. `row.get('respiration_rate', np.nan)` needs a
   `respiration_rate` column to exist in the dataframe being iterated).

### Removing a feature

Delete the line from the extractor. `all_feature_columns` stops including
it automatically. Retrain afterwards — a saved model's `scaler`/`imputer`
were fit on the old column count and won't accept the new (shorter) one
(see §4's compatibility check).

## 4. Changing the EEG channel count (e.g. moving from 8 to 16 or 32 channels)

The channel count is **one variable**, `NUM_EEG_CHANNELS` in `config.py`.
Every file imports it, and every function that takes a `num_eeg_channels`
argument uses it as the default:

```python
# config.py
NUM_EEG_CHANNELS = 30     # change this one line

# which then flows through, in call order:
home_eeg_channel_names(num_channels)          # -> ['Channel_0', ..., 'Channel_{n-1}']
all_feature_columns(home_channels)             # derives the column schema for this channel count
load_home_tested_data(folder_path, num_eeg_channels = NUM_EEG_CHANNELS, timestamp_col_index = None)
combine_home_tested_data(eeg_df, ecg_df, gaze_df, nback_df, num_eeg_channels = NUM_EEG_CHANNELS)
create_home_only_dataset(home_tested_path, num_eeg_channels = NUM_EEG_CHANNELS)
create_clare_dataset(clare_path, num_eeg_channels = NUM_EEG_CHANNELS)
create_main_dataset(clare_path, home_tested_path, num_eeg_channels = NUM_EEG_CHANNELS)
transfer_learning_home_data(data_path, ..., num_eeg_channels = NUM_EEG_CHANNELS)
ContinuousLearning / LiveFeaturePipeline / train_home_lstm   # same default
```

You can still pass `num_eeg_channels=...` explicitly to any of these to
override it for a single call.

**Steps to switch headset:**

1. Set `NUM_EEG_CHANNELS` in `config.py`.
2. **Channels in the recordings.** `prepare_sessions.py` reads the EDF, drops the
   channels in `EEG_EXCLUDE_CHANNELS` (M1, M2) and requires exactly
   `NUM_EEG_CHANNELS` to remain. If the count differs it stops and prints every
   channel name in the file, so you can fix `EEG_EXCLUDE_CHANNELS` or
   `NUM_EEG_CHANNELS`. Re-run it with `--overwrite` afterwards. (The old
   `BRAINFLOW_TIMESTAMP_COLUMN` lookup is only used by the live BrainFlow path
   now, not by training.)
3. **Open-source channel mapping.** `create_main_eeg_dataset` in `dataset.py`
   has a list `target_channel_indices` of the open-source channels that match
   the home headset. It raises an error if its length differs from
   `NUM_EEG_CHANNELS`, so pick matching channels there.
4. **Retrain** the base model, the scaler/imputer and the LSTM (§5).

**CLARE and home-tested must use the *same* channel count within one call to
`create_main_dataset`.** `create_clare_dataset` and the home-side loading both
build their column schema from `all_feature_columns(home_eeg_channel_names(n))`
— if they used different values, `x_clare` and `x_home_features` would have
different column layouts and `np.vstack`-ing them together would either error
or silently misalign columns. `create_main_dataset` already threads one shared
value to both sides — just don't call `create_clare_dataset` and the home
loaders separately with different values if you're combining their output
yourself. Using the single `NUM_EEG_CHANNELS` default everywhere avoids this.

**A model trained on 8 channels cannot be fine-tuned or run on different-channel
data, or vice versa** — it's not a reshape/pad situation. The `home_eeg_*`
columns (channels × 5 bands) a model was trained on carry specific learned
weights calibrated to *that* channel layout. Two checks catch this:

```python
# transfer_learning_home_data (mlp.py)
expected_features = len(all_feature_columns(home_eeg_channel_names(num_eeg_channels)))
if hasattr(scaler, 'n_features_in_') and scaler.n_features_in_ != expected_features:
    raise ValueError(f"Mismatch: Model is made for {num_eeg_channels} channels.")

# ContinuousLearning (lstm.py), when loading a saved LSTM
# raises if the checkpoint's saved num_eeg_channels differs from NUM_EEG_CHANNELS
```

If you hit either, the answer is to retrain with the new channel count, not to
work around the check.

### Partial channel dropout within a session

**Note:** an earlier version of this pipeline included
`detect_connected_channels` (in `signal_processing.py`) — a heuristic that
flagged electrodes with flat/near-zero-variance signal as disconnected for
that session, so dead channels came through as `NaN` (to be imputed)
instead of either being filtered as noise or silently treated as real
zero-power readings. That function is not present in the current
`signal_processing.py`. If you need that handled again (worth having, given a
larger headset won't always get clean contact on every electrode every
session), it should be re-added and wired into `load_home_tested_data`
before relying on partial-connection sessions.

## 5. Training and fine-tuning workflow

```
open_source_data_ml_model(clare_path, home_tested_path)
    -> trains the base MLPClassifier on CLARE + whatever home data exists
    -> saves: models/master_data_model.pkl
              models/master_data_scaler.pkl
              models/master_data_imputer.pkl

transfer_learning_home_data(data_path, ...)
    -> loads the base model/scaler/imputer (never modifies them on disk)
    -> fine-tunes a copy on one home session
    -> saves: models/fine_tuned_home_model_<timestamp>.pkl  (unique per run)
              models/fine_tuned_home_model.pkl               (always overwritten — "latest" pointer)

train_home_lstm(home_root, mlp_path, scaler_path, imputer_path, ...)
    -> loads ALL home sessions under home_root (one subfolder per session, see §6)
    -> stacks each row's MLP probability on as an extra LSTM input feature
    -> trains the LSTM on sliding windows (WINDOW_LEN=10 seconds by default)
    -> splits train/test by GROUP_BY in config.py ('session' or 'user')
    -> saves: models/home_lstm.pt

calibrate_thresholds.py          (after training; see §8)
    -> replays sessions, suggests lighting state thresholds, reports a confidence check
```

Each stage only ever **reads** the stage before it and writes to its own
output files — `transfer_learning_home_data` never overwrites
`master_data_model.pkl`, and `train_home_lstm` never overwrites the MLP.
That means re-running a later stage is always safe to retry without
re-running everything before it, as long as the earlier stage's files still
exist. The default paths (`HOME_DATA_ROOT`, `BASE_MODEL_HOME_SESSION`,
`EXCLUDE_SESSIONS`) come from `config.py`.

## 6. Raw data, prepared sessions, naming and adding more subjects

### Folder structure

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

### Where each prepared file comes from

| Prepared file | Built from | Notes |
|---|---|---|
| `eeg.csv` | the `.edf` in `Signals/`, read with MNE | The header time is read as UK wall-clock time (checked against the ECG's UTC start); use `--edf-clock utc` if a recording turns out to be in UTC. M1 and M2 dropped, resampled 500 Hz to 250 Hz, microvolts. Several `Segment_n.edf` files are supported. |
| `ecg.csv` | `ekg-*.csv` in `Signals/` | 100 Hz. The timestamps in the file come in batches of about 10 samples, so times are rebuilt from the first timestamp and the sample rate (good to about 0.1 s). |
| `gaze.csv` | `*_GAZE_TRACKING.xlsx` | 300 Hz, cropped to the span of the tasks. Reading the xlsx is the slow part of the conversion (a minute or two per block). |
| `labels.csv` | `*_SUMMARY.xlsx`, sheets `PVT_raw`, `NBACK_raw`, `STROOP_raw` | Reaction times of PVT, N-back and Stroop, with the clock offset already removed where needed (see Labels below). |
| `tasks.csv` | `*_TASK_TIMESTAMPS.csv` | The recorded runs only (no practice, no pauses), with each task's questionnaire group. |
| `ratings.json` | the ratings CSV and the lighting docx | Matched by participant and condition number (see Questionnaires and lighting below). |

Not used: `openvibe-*.csv` (the 2-channel ear device), `pulse-*.csv`, the `*-markers.csv` files (empty), `test-*.csv`, and the `.log` files.

### Labels

**How the labels are made.** All four tasks are cut out of each block, but only three give a reaction time for every trial: PVT, N-back and Stroop. Reading is kept (it is listed in `tasks.csv` and takes part in the questionnaire groups) but has no second-level label, so its seconds are not used for training.

- A second is labelled "slow" when the most recent reaction time is slower than that task's own median in that block. Each task is compared with itself, so the very different reaction-time scales never mix.
- A reaction time is carried forward for at most `LABEL_MAX_GAP_SECONDS` (30 s). Longer gaps, such as the pause in the middle of a Stroop run, stay unlabelled.
- The N-back and Stroop reaction times are the keyboard clock's time since it started, so they hold the true reaction time plus a constant for the whole block. The converter subtracts `task_time * 1000`, which keeps them consistent inside a block. Only compare a reaction time with the same block's median. PVT's values are already true reaction times.
- The LSTM's 10-second windows never run across two tasks, and a session's tasks always stay on the same side of the train and test split.

### Questionnaires and lighting

**Questionnaire timing (an assumption).** The paper forms are treated as filled in after every two tasks, and the lighting condition changed after that. So `config.py` groups the tasks in pairs, and each group gets the mean of two NASA-TLX columns:

| Group | Tasks | TLX columns averaged |
|---|---|---|
| 1 | PVT, N-back | T1 and T2 |
| 2 | Stroop, Reading | T3 and T4 |

If the forms turn out to be one per task, set `QUESTIONNAIRE_TASK_GROUPS = (('PVT',), ('N-back',), ('Stroop',), ('Reading',))` and `TLX_COLUMNS_BY_GROUP = ((1,), (2,), (3,), (4,))`, then re-run with `--overwrite`. PANAS, KSS and the lighting ratings exist only as start and end values for the whole block, so they stay block-level.

The four conditions are numbered the same way in the ratings table and the lighting table: 1 baseline, 2 self-adjusted, 3 preference replay, 4 biodynamic (variable lighting). A block is matched from its day and the condition in its file name: `Standard` is condition 1, `Personalised` is condition 2 on day 1 and condition 3 on day 2, and `VTL` or `Biodynamic` is condition 4. The lux and colour temperature are read from the docx text (for example `650 lux3300 K`); an entry that cannot be read cleanly is kept with `check` set to `true`. `load_session_ratings(folder)` in `dataset.py` returns a session's `ratings.json`. The models do not use these values yet.

### Folder naming

Session folders are named `user_<n>_<DD>_<MM>_<YYYY>_test_<n>`:

| Part | Meaning | Example |
|---|---|---|
| `user_<n>` | The participant number. The same person always keeps the same number. | `user_3` |
| `<DD>_<MM>_<YYYY>` | The recording date, day first, two digits for day and month. | `20_10_2026` |
| `test_<n>` | The block's session number (`S1` is block A, `S2` is block B). | `test_1` |

`prepare_sessions.py` writes these names for you. If you create one by hand:
all lowercase, underscores only, never reuse a name, and **never copy one
recording into several folders** (the pipeline would count it several times and
inflate every result, see §9).

**To check your folders:** run

```
python -m light_ml.config
```

It lists every folder under `HOME_DATA_ROOT` and marks each as `OK` or `WARN`,
with the user, date and test number it read from the name. The loaders and
`calibrate_thresholds.py` also print a warning for any folder that doesn't
follow the pattern, but they still load it.

**After preparing sessions**, update the names in `config.py` that point at
specific folders: `EXCLUDE_SESSIONS`, `REPLAY_SESSION` and
`BASE_MODEL_HOME_SESSION`. The defaults are placeholders
(`user_3_20_10_2026_test_1` and `_test_2`).

### Adding more subjects

Put the participant's folders under `raw_data/` and re-run
`python -m light_ml.data_preprocessing.prepare_sessions`. It skips sessions that
already exist (add `--overwrite` to rebuild), and `--participant <n>` limits it
to one person. Then `load_all_home_sessions` picks the new sessions up next run,
skipping (with a printed warning, not a crash) any session that errors out, and
anything named in `EXCLUDE_SESSIONS`.

**Day 1 is not verified.** The layout above was checked on a day 2 folder
(participant 3). Day 1 has a different protocol, and a block whose files don't
match the file-name pattern is skipped without a message. Run the converter on
a day 1 folder and read what it prints.

### How the name is used for train/test splitting

Windows for the LSTM are always built **per session folder**, so a window never
crosses from one recording into another. The train/test split then groups by
`GROUP_BY` in `config.py`:

- `GROUP_BY = 'session'` (the default): each folder is its own group. This works
  with a single user, but a user's other tests can land on the other side of the
  split, which makes results look better than they would on a new person.
- `GROUP_BY = 'user'`: all of one user's tests stay together, so the test set is
  genuinely new people. This needs **at least 2 users**; `train_home_lstm`
  raises a clear error if only one group is found. Folders that don't follow the
  naming pattern are treated as their own group.

**`open_source_data_ml_model` / `create_main_dataset` do not currently use
the multi-session loader** — they still call `load_home_tested_data` on a
single `home_tested_path` (set by `BASE_MODEL_HOME_SESSION`) and label
everything `'Home_User'`. Extending the *classical* (MLP) training pipeline to
real per-subject identity across all subjects (not just the LSTM pipeline,
which already supports it) is a separate piece of work, not something that
falls out of the above for free.

## 7. The continuous pipeline and lighting control

### Prediction side

- **`ContinuousLearning`** (`lstm.py`) wraps the trained
  MLP + a per-user `RunningUserNormalisation` (an online mean/std estimate,
  since you don't have a subject's full-session stats available yet in a
  live stream) + the LSTM. `.observe(row, label=None)` is the main entry
  point — call it once per second with that second's aggregated feature
  row. It returns `None` while warming up (fewer than `window_len` seconds
  of history, or fewer than `normaliser_min_count` observations for a
  stable per-user baseline), and `(probability, smoothed)` once it's ready.
- Passing `label` lets it learn online: every `update_every` labeled
  observations, it does a small gradient step on a replay buffer of recent
  labeled windows (not just the single latest one, to reduce how much one
  noisy label can swing the model). `learning_rate` defaults very low
  (`1e-5`) specifically to limit how much a live, under-labeled stream can
  push the weights around.
- **`EmaSmoother`** exponentially smooths the raw probability
  (`ema_alpha=0.2`) before it's used for anything downstream — the lighting
  shouldn't flicker on every second's raw prediction.

### Lighting side (`lighting_control.py`)

All lighting values sit in a parameter block at the top of the file, each marked
as either taken from the spec document or chosen here (§2 lists them).

```
smoothed probability
    -> Classifier (StateClassifier)      High_Load / Nominal / Relaxed, with hysteresis,
                                         a confirmation count and a minimum dwell time
    -> on a state CHANGE only:
       LightingRules.decide(state, baseline, time of day, occupancy)
           High_Load and CCT < 5000 K  -> CCT to HIGH_LOAD_CCT_TARGET (lux unchanged)
           Fatigue                     -> illuminance +15%
           Relaxed and after 15:00     -> CCT 3000 K, illuminance -20%
           anything else               -> back to the baseline
    -> LightingMapper                    holds the current set-point, clamped to 300-750 lux
                                         and 2700-6500 K
```

How it behaves:
- **Baseline and restore.** The pipeline keeps a baseline set-point (starting at
  `DEFAULT_CCT` / `DEFAULT_LUX`). Rules adjust the *baseline*, not the current
  value, and the lights return to the baseline when the state no longer needs an
  adjustment. Repeated Relaxed periods therefore don't stack.
- **Manual override** (`pipeline.register_manual_override(timestamp, cct, lux)`):
  pauses automation for `OVERRIDE_SUSPEND_MINUTES`, logs the baseline state and
  the manual values to `data/lighting_overrides.csv`, and makes the manual values
  the new baseline. Updating user preference weights from overrides is not done
  yet (it needs lighting logs).
- **Occupancy** comes from `occupancy_fn`, which defaults to always occupied
  because there is no sensor. An unoccupied room is left alone.
- **Output callback:** `on_output(cct, lux, probability, smoothed, state, lighting_changed)`.
  Send a command to the luminaire only when `lighting_changed` is true.
  `live_source.py` does not pass an `on_output` yet, so a live run currently
  only prints its lux and CCT values and sends nothing to the luminaire (§12).
- **The replay clock.** The `__main__` replay in `live_data_pipeline.py`
  simulates the time of day from the session's start time, and prints it on
  every line. A session recorded before 15:00 will never trigger the Relaxed
  rule, however calm the occupant.
- **Decision runtime** is recorded in `pipeline.decision_runtimes` for the
  optimiser-runtime KPI.
- **Replaying sessions.** `python -m light_ml.pipeline.live_data_pipeline` replays every
  session under `HOME_DATA_ROOT` except those in `EXCLUDE_SESSIONS`, in
  chronological order (user, date, test number). Pass a folder name to replay just
  one. Each session gets a fresh pipeline and a fresh `ContinuousLearning`, so the
  running normaliser, window, smoothing and replay buffer start clean. With
  `CARRY_LEARNING = True` (in the `__main__` block) each session starts from the
  LSTM weights the previous session ended with; with `False` every session starts
  from `models/home_lstm.pt`. Each session's weights are saved to
  `models/continuous_lstm_<session>.pt` (`home_lstm.pt` is never overwritten), and a
  summary of decisions, lighting changes and median decision time is printed at the end.
  Replaying sessions the LSTM was trained on tests the control logic, not how well the
  model generalises.

## 8. Calibrating the state thresholds

`calibrate_thresholds.py` replays every session under `HOME_DATA_ROOT` through
the live pipeline and collects the smoothed probability.

```
python -m light_ml.control.calibrate_thresholds
python -m light_ml.control.calibrate_thresholds --include user_1_24_07_2026_test_1 --min-dwell 300
```

It prints:
1. The spread of the smoothed probability per session, and percentile-based
   threshold suggestions with the state changes per hour they would cause.
2. A comparison against the reaction-time labels: the AUC with a 95% confidence
   interval and a permutation p-value, a verdict on whether the model shows any
   real signal, a table of hit and false-alarm rates at candidate thresholds,
   and label-based thresholds capped by `--max-false-alarm`.

Things to know:
- Sessions that give the same values are counted once, with a note, so a
  duplicated recording can't inflate the sample.
- Below 5 independent sessions the interval resamples events, which is on the
  optimistic side. From 5 sessions up it resamples whole sessions.
- The hit rates are optimistic if the model was trained on the same sessions.
  Use `--include` with a session the model has not seen.
- Rerun it after every retraining: the model's output scale shifts.
- Copy the thresholds you settle on into the top block of `lighting_control.py`.

## 9. Evaluation: pitfalls worth knowing before trusting a number

- **Always use a grouped split** (`GroupShuffleSplit`/`GroupKFold`, grouped
  by subject/session ID), never a plain random split, for anything
  involving CLARE or multi-session home data — a plain split lets
  near-identical adjacent-second rows from the same subject leak across
  train/test and inflates accuracy in a way that doesn't reflect real
  generalization to a new person. Prefer `GROUP_BY = 'user'` once you have
  several users.
- **Never put the same recording in more than one folder.** Duplicates make
  held-out sessions identical to training sessions, so accuracy and AUC measure
  memory, not generalisation. `calibrate_thresholds.py` warns about this.
- **A single split isn't a reliable estimate**, especially with few
  subjects/sessions. Prefer multiple `GroupShuffleSplit` draws or
  `GroupKFold`, and report a range, not one number. The confidence check in
  §8 does this for the AUC.
- **The CLARE paper itself reports two very different numbers for the same
  modalities** — 10-fold CV (not grouped by subject, so leaky) vs.
  leave-one-subject-out (grouped, fair). If comparing against their
  results, make sure you're comparing against their LOSO numbers, since
  this codebase's `GroupShuffleSplit`-based evaluation is the LOSO-style
  protocol, not 10-fold.
- **Check per-source accuracy separately** (CLARE vs. home-tested), not
  just an aggregate — a model that's collapsed to predicting one class can
  still show a deceptively high aggregate accuracy if the test set happens
  to be skewed toward that class.

## 10. Environment

See `requirements.txt`. Use a virtual environment (Python 3.10 or newer is
recommended) and install from the project root:

```
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
```

With `uv`, create the environment with `uv venv --python 3.10 .venv` and install
with `uv pip install -r requirements.txt`. A `uv`-created environment has no `pip`
inside it, so a bare `pip` or `pip3` finds a different Python on the PATH and
installs there. Check with `which python` (it should end in `.venv/bin/python`).
Python 3.10 to 3.12 is the safe range; very new Python versions often lack
wheels for torch and brainflow.

`mne` reads the EDF files and `openpyxl` reads the xlsx files; both are needed by
`prepare_sessions.py`.

`numpy>=2.0` is a hard requirement — `compute_band_powers` uses
`np.trapezoid`, which doesn't exist before NumPy 2.0. The other minimum
versions are chosen so they work with NumPy 2 (older pandas, SciPy,
scikit-learn and PyTorch releases were built against NumPy 1). `scikit-learn>=1.2`
is needed for `SimpleImputer(keep_empty_features=True)`, used in `mlp.py`.
`imbalanced-learn` provides `imblearn` (SMOTE and `RandomUnderSampler`), which
`mlp.py` imports.

`requirements.txt` has two sections. The first (training and live streaming,
including `pylsl` and `brainflow`) is the `light_ml` environment. The second
(PsychoPy, Tobii, openpyxl, opencv) is for the task battery,
`DyLiOpt new code.py`, which also needs `pylsl` and `enocean_lighting.py` next
to it. PsychoPy and the Tobii SDK often support only older Python versions and
may not support NumPy 2. PsychoPy 2026.2.5 did install next to NumPy 2.2 on
Python 3.10 without a conflict, so one environment may be enough; if pip does
report a conflict, install the second section into a separate environment. The two programs only talk through LSL and
the saved files, so they can run in different environments, and even on
different machines on the same network (LSL needs the same subnet and open
UDP ports).

`raw_data/`, `data/` and `models/` are not tracked by git (see `.gitignore`;
`raw_data/` also holds participant names, so keep it out of the repo), so a fresh
clone has to be given its recordings, and the trained model files are rebuilt
with the training commands in §1. Each folder keeps a `.gitkeep` file so it
exists after cloning; the training code writes into `models/` and fails if it
is missing.

## 11. Known gaps and open decisions

- **Spec values that were assumed.** The spec's High_Load rule is cut off after
  `Current CCT < 5000K`, so the action (raise CCT to `HIGH_LOAD_CCT_TARGET`,
  leave lux alone) is an assumption. The starting lighting, the override pause
  `X`, and the dwell/hysteresis numbers are also chosen here, not given by the spec.
- **Fatigue is never detected.** `FATIGUE` exists as a state and has a rule, but
  the model is a binary high/low load model, so nothing produces it. It needs
  fatigue labels (e.g. KSS) or a fatigue index.
- **Relaxed is switched off** by default (`LOW_THRESHOLD = 0.0`) until the model
  shows a usable signal on that side.
- **No occupancy source** yet; `occupancy_fn` assumes always occupied.
- **ECG is recorded now, but only crudely used.** The new sessions have a clean
  100 Hz ECG, but the model's ECG feature is the mean voltage per second, which
  says little about heart state. Heart rate and HRV features are not built.
- **No lighting logs yet.** Lighting inputs are not model inputs,
  and the NSGA-II optimiser, energy objective and comfort score from the spec
  are not built.
- **Live luminaire output is not wired.** A live run decides and prints lighting
  values but sends nothing to the luminaire (§12). The EnOcean stick can only be
  opened by one program, and the task battery already uses it.
- **ECG is not streamed live yet.** The ECG input stays at `waiting` and the
  imputer fills its features.
- **Live N-back reaction times are not stimulus-locked.** The task battery's
  keyboard clock is never reset per trial, so `rt` is time since the keyboard was
  created. The converter subtracts `task_time * 1000` to compensate (N-back and Stroop), and the live
  stream sends the same corrected value. It is an approximation that drifts
  between tasks and runs, but the median split still works.
- **Live EEG does not match the training EEG yet.** Training uses a 30-channel
  amplifier recorded to EDF; `live_source.py` reads a BrainFlow board (§12).
- **Labels exist only inside the recorded PVT, N-back and Stroop runs** (about
  850 labelled seconds per block for participant 3). Reading has no per-trial
  reaction time, so it is not used for labels, and the pause in the middle of a
  Stroop run stays unlabelled.
- **The ratings are not used by the models.** They are stored in each session's
  `ratings.json`. The questionnaire timing (one form per two tasks) is an
  assumption, set in `config.py`.
- **The ratings CSV and the lighting docx may be incomplete.** Sessions without a
  matching row are still built, with empty ratings, and the converter lists them.
- **Day 1 sessions are unverified** (§6).
- **EEG and tasks are synchronised by clock only.** The EDF has no task markers
  (its annotations are impedance readings), so alignment depends on the EDF
  header time. The unix times in `eeg.csv` are good to about a second.
- **Weak model signal.** On the earlier single-session data the probability barely separates
  slow from fast reactions (AUC about 0.58 with a wide interval). Treat the
  lighting side as a demonstration of the control logic until there are more
  independent sessions.
- `detect_connected_channels` (partial channel dropout within a session)
  is missing from the current `signal_processing.py` — see §4.
- The classical MLP training pipeline (`create_main_dataset`) doesn't yet
  use `load_all_home_sessions` — it's still single-session. Extending it
  to real multi-subject home data is separate work from the LSTM side,
  which already supports it.

## 12. Live run: task battery to live pipeline

### How the pieces connect

```
DyLiOpt new code.py  --LSL-->  live_source.py  -->  LiveFeaturePipeline  -->  ContinuousLearning (MLP + LSTM)
  (Tobii, N-back)                  ^                                               |
                                   |                                               v
EEG board --BrainFlow--------------+                                     Classifier -> LightingRules -> LightingMapper
ECG app --LSL (type EKG)-----------+
```

`live_source.py` runs one thread per input. Each calls a `push_*` method on the
pipeline with a Unix timestamp. Every second the pipeline cuts the most recent
window from its buffers, builds one feature row (the same band-power, ECG and gaze
features used in training), and calls `ContinuousLearning.observe()`. That is the
LSTM step. `DelayedPipeline` in `live_source.py` evaluates each tick
`LATENCY_SECONDS` (0.3 s) in the past, so slightly late samples are still in the
window.

### Streams

The task battery publishes four LSL outlets:

| Stream | Type | Contents |
|---|---|---|
| `TriggerStream` | Markers | numeric event codes (int32) |
| `TriggerStreamLabels` | Markers | `<code>:<label>` text |
| `GazeStream` | Gaze | gaze x, gaze y, left pupil, right pupil; irregular rate; valid samples only |
| `NBackEvents` | NBack | reaction time (ms) of each correct target in the real run (not practice), as `RT - task_time * 1000`, matching what `prepare_sessions.py` writes to `labels.csv` |

The last two are what `live_source.py` subscribes to, together with an ECG stream
(type `EKG`) from your ECG app, if you have one. Marker streams are published for
other recorders; the live pipeline does not read them. EEG does not use LSL: it is
read from the board by BrainFlow.

Timestamps: LSL stamps are converted to Unix time with an offset measured once at
start-up (`lsl_to_unix_offset`), so they line up with BrainFlow's Unix timestamps
when both run on one machine. Across machines, keep the clocks synchronised (NTP).

### Board settings

Set `BOARD_ID` and `BOARD_PARAMS` at the top of `live_source.py`. They are passed to
BrainFlow, so the board must be the one that recorded the training data.

| Device | `BOARD_ID` | `BOARD_PARAMS` |
|---|---|---|
| OpenBCI Cyton (USB dongle) | `0` | `{'serial_port': <port>}` |
| OpenBCI Cyton + Daisy | `2` | same (needs `NUM_EEG_CHANNELS = 16` and retrained models) |
| Synthetic board (no hardware) | `-1` | `{}` (also set `EEG_ROWS_MODE = 'board'`) |

The keys of `BOARD_PARAMS` are attribute names of BrainFlow's `BrainFlowInputParams`
(`serial_port`, `ip_address`, `mac_address`, ...). Close any other program that has
the board open first.

### EEG source: training versus live

Training EEG comes from the 30-channel EDF recordings (M1 and M2 dropped,
resampled to 250 Hz, see §6). The live path above reads a BrainFlow board. Those are different
devices, so a live run on a BrainFlow board does **not** feed the model the same
kind of input it was trained on. To make live runs valid, the live EEG has to come
from the same 30-channel amplifier, with the same channels in the same order, at
`EEG_FS` (250 Hz), in microvolts. Whether that amplifier streams over LSL (in which
case `LslSource` can read it with a small change to `live_source.py`) is still to be
decided.

`EEG_ROWS_MODE = 'loader'` and `BRAINFLOW_TIMESTAMP_COLUMN` only matter for the
old BrainFlow board path. Training no longer uses them.

### What a live run does

- Prints `Streams -> EEG: ok | ECG: waiting | Gaze: ok | NBack: ok` every
  `STATUS_EVERY_SECONDS`. A stream shows `LOST` after `STALE_AFTER_SECONDS` of
  silence. N-back only produces events on correct hits, so it has its own limit
  in `STALE_AFTER_OVERRIDES` (120 s).
- Warms up for about 30 s (the longer of `WINDOW_LEN` and the normaliser's minimum
  count), then prints one line per second: P(high load), smoothed value, state, lux
  and CCT.
- Trains online from N-back labels. The labeller (`RunningMedianLabeler`) waits for
  10 reaction times and then labels each one slow or fast against the running
  median.
- Saves the live LSTM weights to `models/live_lstm_<timestamp>.pt` on Ctrl C. It
  never overwrites `home_lstm.pt`.

### Running it

1. Train the models if they do not exist (`mlp`, then `lstm`; §5).
2. Start the task battery.
3. `python -m light_ml.pipeline.live_source --list` should show the four streams
   (`GazeStream` carries data once the eye tracker starts, `NBackEvents` only during
   the real N-back task).
4. `python -m light_ml.pipeline.live_source`.

### Sending commands to the luminaire

Not done yet. Pass an `on_output` callback to `LiveFeaturePipeline` and send a
command only when `lighting_changed` is true (§7). The EnOcean stick can be opened
by only one program, so route live commands through the task battery's
`enocean_lighting.py` session or run perturbation and live control separately.