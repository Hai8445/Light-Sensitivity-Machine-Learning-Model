# Developer Guide — Light Sensitivity ML Pipeline

This covers what you need to know to extend or modify this codebase: adding
features, changing the EEG channel count, adding more home-tested subjects,
and how the classical-ML and LSTM/continuous pieces fit together.

It documents the code as it currently stands, including a couple of things
worth fixing or deciding on — those are called out explicitly rather than
glossed over.

## 1. File map

| File | What it's for |
|---|---|
| `data_cleaning.py` | Low-level signal processing: filters (bandpass/lowpass/highpass/notch), Welch's-method band power, z-score normalization. No knowledge of "subjects" or "features" — just signal math. |
| `data_prep.py` | Everything about turning raw CSV/`.mat` exports into feature matrices: loading CLARE and home-tested data, the feature-extractor system, and the dataset-builder functions (`create_main_dataset`, `create_home_only_dataset`, `create_clare_dataset`). |
| `model_building.py` | Training and fine-tuning the classical (scikit-learn `MLPClassifier`) model. Entry points: `open_source_data_ml_model` (train the base model on CLARE + home data), `transfer_learning_home_data` (fine-tune the base model on one home session). |
| `model_lstm_continuous.py` | The LSTM that sits on top of the MLP for continuous/streaming use — takes a window of recent per-second predictions and models how load changes over time. Also has the batch trainer (`train_home_lstm`) for training it across many home sessions at once. |
| `live_data_pipeline.py` | Wires live (or replayed) sensor data into `ContinuousLearning`, one tick at a time, and maps the output into a lighting suggestion via `LightingMapper`. |

## 2. The modular feature system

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
signals (CLARE has 4 EEG channels + EDA; home has up to 32 EEG channels, no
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

1. Write `extract_respiration_features(row, col)` in `data_prep.py`,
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
(see §5's compatibility check).

## 3. Changing the EEG channel count (e.g. moving from 8 to 32 channels)

This is threaded through the whole home-tested pipeline as a
`num_eeg_channels` parameter — it is **not** a constant you edit in one
place. Here's the full chain, in call order:

```python
# data_cleaning.py / data_prep.py
home_eeg_channel_names(num_channels)          # -> ['Channel_0', ..., 'Channel_{n-1}']
all_feature_columns(home_channels)             # derives the column schema for this channel count
load_home_tested_data(folder_path, num_eeg_channels=8, timestamp_col_index=22)
combine_home_tested_data(eeg_df, ecg_df, gaze_df, nback_df, num_eeg_channels=8)
create_home_only_dataset(home_tested_path, num_eeg_channels=8)
create_clare_dataset(clare_path, num_eeg_channels=8)
create_main_dataset(clare_path, home_tested_path, num_eeg_channels=8)

# model_building.py
open_source_data_ml_model(clare_path, home_tested_path, num_eeg_channels=8)
transfer_learning_home_data(data_path, ..., num_eeg_channels=8)
```

**To switch to the 32-channel device:** pass `num_eeg_channels=32` at
whichever entry point you're calling (`open_source_data_ml_model` for a
fresh training run, `transfer_learning_home_data` for fine-tuning). It
propagates through everything above automatically.

**Two things that do *not* change automatically and need your attention:**

1. **`timestamp_col_index` in `load_home_tested_data`.** BrainFlow's raw
   CSV layout (which column holds the Unix timestamp) depends on the
   specific board, not just the channel count — it is *not* simply "22 +
   extra channels." Check an actual export from the 32-channel device and
   pass the real column index explicitly:
   ```python
   load_home_tested_data(folder_path, num_eeg_channels=32, timestamp_col_index=<verify this>)
   ```
2. **CLARE and home-tested must use the *same* `num_eeg_channels` within
   one call to `create_main_dataset`.** `create_clare_dataset` and the
   home-side loading both build their column schema from
   `all_feature_columns(home_eeg_channel_names(num_eeg_channels))` — if
   they ever used different values, `x_clare` and `x_home_features` would
   have different column layouts and `np.vstack`-ing them together would
   either error or silently misalign columns. `create_main_dataset`
   already threads one shared value to both sides correctly — just don't
   call `create_clare_dataset`/the home loaders separately with different
   values if you're combining their output yourself.

**A model trained on 8 channels cannot be fine-tuned or run on 32-channel
data, or vice versa** — it's not a reshape/pad situation. The 40
`home_eeg_*` columns (8 channels × 5 bands) a model was trained on carry
specific learned weights calibrated to *that* channel layout; swapping in
160 columns (32 × 5) means different information in different positions,
not more of the same thing. `transfer_learning_home_data` checks for this
before doing any real work:

```python
expected_features = len(all_feature_columns(home_eeg_channel_names(num_eeg_channels)))
if hasattr(scaler, 'n_features_in_') and scaler.n_features_in_ != expected_features:
    raise ValueError(f"Mismatch: Model is made for {num_eeg_channels} channels.")
```

If you hit this, the answer is to retrain the base model with the new
`num_eeg_channels` via `open_source_data_ml_model`, not to work around the
check.

### Partial channel dropout within a session

**Note:** an earlier version of this pipeline included
`detect_connected_channels` (in `data_cleaning.py`) — a heuristic that
flagged electrodes with flat/near-zero-variance signal as disconnected for
that session, so dead channels came through as `NaN` (to be imputed)
instead of either being filtered as noise or silently treated as real
zero-power readings. That function is not present in the current
`data_cleaning.py`. If you need that handled again (worth having, given a
32-channel headset won't always get clean contact on every electrode every
session), it should be re-added and wired into `load_home_tested_data`
before relying on partial-connection sessions.

## 4. Training and fine-tuning workflow

```
open_source_data_ml_model(clare_path, home_tested_path, num_eeg_channels)
    -> trains the base MLPClassifier on CLARE + whatever home data exists
    -> saves: models/master_data_model.pkl
              models/master_data_scaler.pkl
              models/master_data_imputer.pkl

transfer_learning_home_data(data_path, num_eeg_channels, ...)
    -> loads the base model/scaler/imputer (never modifies them on disk)
    -> fine-tunes a copy on one home session
    -> saves: models/fine_tuned_home_model_<timestamp>.pkl  (unique per run)
              models/fine_tuned_home_model.pkl               (always overwritten — "latest" pointer)

train_home_lstm(home_root, mlp_path, scaler_path, imputer_path, num_eeg_channels, ...)
    -> loads ALL home sessions under home_root (one subfolder per session/subject)
    -> stacks each row's MLP probability on as an extra LSTM input feature
    -> trains the LSTM on sliding windows (WINDOW_LEN=10 seconds by default)
    -> saves: models/home_lstm.pt
```

Each stage only ever **reads** the stage before it and writes to its own
output files — `transfer_learning_home_data` never overwrites
`master_data_model.pkl`, and `train_home_lstm` never overwrites the MLP.
That means re-running a later stage is always safe to retry without
re-running everything before it, as long as the earlier stage's files still
exist.

## 5. Adding more home-tested subjects (the 30-subject plan)

`train_home_lstm` / `load_all_home_sessions` already expect **one
subdirectory per session/subject** under a common root:

```
data/home_tested_data/
    23_07_2026_Test/        <- one existing session
        BrainFlow-RAW_....csv
        ekg_....csv
        ..._GAZE_TRACKING_....csv
        ..._SUMMARY_NBACK_raw_....csv
    subject_02_session/
        ...
    subject_03_session/
        ...
```

```python
load_all_home_sessions(home_root, num_eeg_channels=8, exclude_sessions=())
```

iterates every subdirectory, calls `create_home_only_dataset` on each, and
concatenates the results — skipping (with a printed warning, not a crash)
any session that errors out, and skipping anything named in
`exclude_sessions`.

**To add the 30 new subjects:** drop each one's four CSVs into its own
subdirectory under `data/home_tested_data/`, named however you like (the
folder name becomes that subject's group ID for `GroupShuffleSplit`/
`GroupKFold` — keep names unique per subject). Nothing else needs to
change; `load_all_home_sessions` picks them up automatically next run.

**`open_source_data_ml_model` / `create_main_dataset` do not currently use
this multi-session loader** — they still call `load_home_tested_data` on a
single `home_tested_path` and label everything `'Home_User'`. Extending the
*classical* (MLP) training pipeline to real per-subject identity across all
30 subjects (not just the LSTM pipeline, which already supports it) is a
separate piece of work, not something that falls out of the above for
free.

## 6. The continuous / LSTM pipeline

- **`ContinuousLearning`** (`model_lstm_continuous.py`) wraps the trained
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
  (`alpha=0.2`) before it's used for anything downstream — the lighting
  shouldn't flicker on every second's raw prediction.
- **`LightingMapper`** turns a smoothed 0–1 load signal into a brightness/
  colour-temperature pair.
- **`live_data_pipeline.py`** is the glue: `SampleBuffer` holds recent
  timestamped samples per signal, `LiveFeaturePipeline._process_tick`
  builds one feature row per `window_size` tick from whatever's in the
  buffers and calls `learner.observe(...)` on it. The `__main__` block
  replays a recorded session through this at real timestamps rather than
  truly live hardware input — useful for testing the pipeline without a
  live headset connected.

## 7. Evaluation: pitfalls worth knowing before trusting a number

- **Always use a grouped split** (`GroupShuffleSplit`/`GroupKFold`, grouped
  by subject/session ID), never a plain random split, for anything
  involving CLARE or multi-session home data — a plain split lets
  near-identical adjacent-second rows from the same subject leak across
  train/test and inflates accuracy in a way that doesn't reflect real
  generalization to a new person.
- **A single split isn't a reliable estimate**, especially with few
  subjects/sessions (e.g. one home session historically). Prefer multiple
  `GroupShuffleSplit` draws or `GroupKFold`, and report a range, not one
  number.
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

## 8. Environment

See `requirements.txt`. Install with:

```
pip install -r requirements.txt
```

`numpy>=2.0` is a hard requirement — `compute_band_powers` uses
`np.trapezoid`, which doesn't exist before NumPy 2.0. `scikit-learn>=1.2`
is required for `SimpleImputer(keep_empty_features=True)`, used throughout
`model_building.py`.

## 9. Known gaps (not addressed by this guide, flagged for follow-up)

- `detect_connected_channels` (partial channel dropout within a session)
  is missing from the current `data_cleaning.py` — see §3.
- The classical MLP training pipeline (`create_main_dataset`) doesn't yet
  use `load_all_home_sessions` — it's still single-session. Extending it
  to real multi-subject home data is separate work from the LSTM side,
  which already supports it.