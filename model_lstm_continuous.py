import numpy as np
import torch
import torch.nn as nn
import joblib

from collections import deque
from pathlib import Path

from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from torch.utils.data import TensorDataset, DataLoader

from data_config import NUM_EEG_CHANNELS, HOME_DATA_ROOT, EXCLUDE_SESSIONS, session_group_id, validate_session_name

from data_cleaning.data_prep import build_home_feature_row, home_eeg_channel_names, all_feature_columns, load_home_tested_data, combine_home_tested_data, create_home_only_dataset

WINDOW_LEN = 10
class LSTMModule(nn.Module):
    def __init__(self, input_size, hidden_size = 32, num_layers = 1, dropout = 0.2):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first = True, dropout = dropout if num_layers > 1 else 0)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(self.drop(out[:, -1, :])).squeeze(-1)


    def init_hidden(self, device = 'cpu'):
        h0 = torch.zeros(self.num_layers, 1, self.hidden_size, device = device)
        c0 = torch.zeros(self.num_layers, 1, self.hidden_size, device = device)

        return (h0, c0)

class EmaSmoother:
    def __init__(self, alpha = 0.2):
        self.alpha = alpha
        self.value = None

    def update(self, probability):
        if self.value is None:
            self.value = probability
        else:
            self.value = self.alpha * probability + (1 - self.alpha) * self.value
        return self.value

# Define Constraints
LUX_MIN, LUX_MAX = 300, 750
CCT_MIN, CCT_MAX = 2700, 6500


def make_windows(x, y, groups, window_len = WINDOW_LEN, stride = 1):
    groups = np.asarray(groups)
    x = np.asarray(x)
    y = np.asarray(y)

    boundaries = np.flatnonzero(groups[1:] != groups[:-1]) + 1
    starts = np.r_[0, boundaries]
    ends = np.r_[boundaries, len(groups)]

    xs, ys, gs = [], [], []
    for start, end in zip(starts, ends):
        for stop in range(start+ window_len, end + 1, stride):
            xs.append(x[stop - window_len:stop])
            ys.append(y[stop - 1])
            gs.append(groups[start])

    if not xs:
        return (np.empty((0, window_len, x.shape[1]), dtype = np.float32), np.empty(0, dtype = np.float32), np.empty(0, dtype = groups.dtype))

    return np.stack(xs).astype(np.float32), np.asarray(ys, dtype = np.float32), np.asarray(gs)

def load_all_home_sessions(home_root, num_eeg_channels = NUM_EEG_CHANNELS, exclude_sessions = ()):
    xs, ys, ids = [], [], []

    for session_directory in sorted(p for p in Path(home_root).iterdir() if p.is_dir()):
        if session_directory.name in exclude_sessions:
            continue

        issue = validate_session_name(session_directory.name)
        if issue:
            print(f"Warning {issue}")

        try:
            x, y, _, _ = create_home_only_dataset(str(session_directory), num_eeg_channels = num_eeg_channels)
        except Exception as err:  # If incomplete dataset
            print(f"Skipping session {session_directory.name}: {err}")
            continue
 
        xs.append(x)
        ys.append(y)
        ids.append(np.array([session_directory.name] * len(y)))
 
    print(f"Loaded {len(xs)} sessions")
 
    return np.vstack(xs), np.concatenate(ys), np.concatenate(ids)

def prepare_home_features(home_root, mlp_path, scaler_path, imputer_path, num_eeg_channels = NUM_EEG_CHANNELS ,exclude_sessions = ()):
    mlp = joblib.load(mlp_path)
    scaler = joblib.load(scaler_path)
    imputer = joblib.load(imputer_path)

    x_home, y_home, ids_home = load_all_home_sessions(home_root, num_eeg_channels, exclude_sessions)
    x_scaled = scaler.transform(imputer.transform(x_home))
    mlp_probabilities = mlp.predict_proba(x_scaled)[:, 1]
    stacked = np.hstack([x_scaled, mlp_probabilities[:, None]])

    return stacked, y_home.astype(int), ids_home

@torch.no_grad()
def prediction_windows(model, x_win, device = 'cpu', batch_size = 512):
    model.eval()
    out = []
    for i in range(0, len(x_win), batch_size):
        xb = torch.from_numpy(x_win[i: i + batch_size]).to(device)
        out.append(torch.sigmoid(model(xb)).cpu().numpy())

    return np.concatenate(out)

def evaluate(model, x_win, y_win, device = 'cpu'):
    probabilities = prediction_windows(model, x_win, device)
    accuracy = float(((probabilities > 0.5) == (y_win > 0.5)).mean())
    if len(np.unique(y_win)) > 1:
        auc = roc_auc_score(y_win, probabilities)
    else:
        auc = float('nan')

    return accuracy, auc

def train_epochs(model, optimiser, x_win, y_win, epochs, batch_size = 64, device = 'cpu', eval_sets = None, stage = ''):
    positive_rate = float(y_win.mean())
    pos_rate = torch.tensor([(1 - positive_rate) / max(positive_rate, 1e-6)], device = device)
    
    loss_fn = nn.BCEWithLogitsLoss(pos_weight = pos_rate)
    loader = DataLoader(TensorDataset(torch.from_numpy(x_win), torch.from_numpy(y_win)), batch_size = batch_size, shuffle = True)

    for epoch in range(1, epochs + 1):
        model.train()
        running = 0

        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            loss = loss_fn(model(xb), yb)
            optimiser.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1)
            optimiser.step()
            running += loss.item() * len(xb)

        message = f"[{stage}] epoch {epoch}, train loss {running / len(x_win):.4f}"
        for name, (xv, yv) in (eval_sets or {}).items():
            acc, auc = evaluate(model, xv, yv, device)
            message += f" , {name} acc {acc:.3f} auc {auc:.3f}"

        print(message)

def train_home_lstm(home_root, mlp_path = 'models/master_data_model.pkl', scaler_path = 'models/master_data_scaler.pkl', imputer_path = 'models/master_data_imputer.pkl', save_path = 'models/home_lstm.pt', exclude_sessions = EXCLUDE_SESSIONS, num_eeg_channels = NUM_EEG_CHANNELS, window_len = WINDOW_LEN, hidden_size = 32, num_layers = 1, epochs = 20, device = 'cpu'):
    torch.manual_seed(42)
    np.random.seed(42)

    x_h, y_h, ids_h = prepare_home_features(home_root, mlp_path, scaler_path, imputer_path, num_eeg_channels, exclude_sessions)
    xh_win, yh_win, gh_win = make_windows(x_h, y_h, ids_h, window_len)
    print(f"Home windows: {xh_win.shape}")

    positive_rate = float(yh_win.mean())
    print(f"Positive (high-load) window rate: {positive_rate:.3f}")

    splitter = GroupShuffleSplit(n_splits = 1, test_size = 0.2, random_state = 42)
    train_idx, test_idx = next(splitter.split(np.zeros(len(yh_win)), yh_win, groups = gh_win))

    mlp_feature = xh_win[test_idx][:, -1, -1]
    print(f"MLP input stats on test set: min = {mlp_feature.min():.3f}, "
        f"max = {mlp_feature.max():.3f}, mean = {mlp_feature.mean():.3f}")

    mlp_only_auc = roc_auc_score(yh_win[test_idx], xh_win[test_idx][:, -1, -1])
    print(f"Area under curve (model rating): {mlp_only_auc}")

    model = LSTMModule(xh_win.shape[2], hidden_size, num_layers).to(device)
    optimiser = torch.optim.Adam(model.parameters(), lr = 1e-3)
    train_epochs(model, optimiser, xh_win[train_idx], yh_win[train_idx], epochs, device = device, eval_sets = {'home test': (xh_win[test_idx], yh_win[test_idx])}, stage = 'home')
    torch.save({
        'model_state': model.state_dict(),
        'input_size': xh_win.shape[2],
        'hidden_size': hidden_size, 
        'num_layers': num_layers,
        'window_len': window_len,
        'num_eeg_channels': num_eeg_channels,
    }, save_path)
    print(f'Saved {save_path}')

    return model


class RunningUserNormalisation:
    def __init__(self, n_features, min_count = 30):
        self.min_count = min_count
        self.n = np.zeros(n_features)
        self.mean = np.zeros(n_features)
        self.mean2 = np.zeros(n_features)

    def update_and_transform(self, x):
        v = x[0].astype(float)
        valid = ~np.isnan(v)
        self.n[valid] += 1
        delta = np.where(valid, v - self.mean, 0)
        self.mean[valid] += delta[valid] / self.n[valid]
        delta2 = np.where(valid, v - self.mean, 0)
        self.mean2 += delta * delta2

        out = np.full_like(v, np.nan)
        ok = valid & (self.n >= self.min_count)

        std = np.sqrt(self.mean2[ok] / self.n[ok])
        std[std == 0] = 1e-8
        out[ok] = (v[ok] - self.mean[ok]) / std

        return out[None, :]

class ContinuousLearning:
    def __init__(self,
                mlp_path,
                scaler_path,
                imputer_path,
                lstm_path = None,
                num_eeg_channels = NUM_EEG_CHANNELS,
                hidden_size = 32,
                num_layers = 1,
                window_len = WINDOW_LEN,
                learning_rate = 1e-5, # Incredibly low learning rate to prevent overfitting
                update_every = 8,
                replay_size = 64,
                ema_alpha = 0.2,
                normaliser_min_count = 30,
                device = 'cpu'):
        
        self.num_eeg_channels = num_eeg_channels
        self.home_channels = home_eeg_channel_names(num_eeg_channels)
        self.feature_columns = all_feature_columns(self.home_channels)
        self.device = device

        self.mlp = joblib.load(mlp_path)
        self.scaler = joblib.load(scaler_path)
        self.imputer = joblib.load(imputer_path)

        if lstm_path:
            checkpoint = torch.load(lstm_path, device)
        else:
            checkpoint = None
        # Match the pre trained weights
        if checkpoint is not None:
            if checkpoint.get('num_eeg_channels', num_eeg_channels) != num_eeg_channels:
                raise ValueError(f"{lstm_path} was trained with {checkpoint['num_eeg_channels']} EEG channels but NUM_EEG_CHANNELS = {num_eeg_channels}. Model requires retraining.")

            hidden_size = checkpoint['hidden_size']
            num_layers = checkpoint['num_layers']
            window_len = checkpoint['window_len']

        input_size = len(self.feature_columns) + 1
        self.window_len = window_len
        self.model = LSTMModule(input_size, hidden_size, num_layers).to(device)

        if checkpoint is not None:
            self.model.load_state_dict(checkpoint['model_state'])
        
        self.optimiser = torch.optim.Adam(self.model.parameters(), lr = learning_rate)
        self.loss_fn = nn.BCEWithLogitsLoss()

        self.normaliser = RunningUserNormalisation(len(self.feature_columns), min_count = normaliser_min_count)
        self.warmup_steps = max(window_len, normaliser_min_count)

        self._steps = 0
        self.window = deque(maxlen = window_len)
        self.replay = deque(maxlen = replay_size)
        self.update_every = update_every
        self._labels_since_update = 0

        self.ema = EmaSmoother(alpha = ema_alpha)
        self.last_probability = None
        self.last_smoothed = None

        self.hidden = self.model.init_hidden(device)
        self.last_prediction = None

    def _build_input_vector(self, row):
        home_features = build_home_feature_row(row, channels = self.home_channels)
        full_row = {col: home_features.get(col, np.nan) for col in self.feature_columns}

        output = np.array([[full_row[col] for col in self.feature_columns]])

        return output

    def observe(self, row, label = None):
        x = self._build_input_vector(row)
        x = self.normaliser.update_and_transform(x)
        x_scaled = self.scaler.transform(self.imputer.transform(x))

        mlp_pred = self.mlp.predict_proba(x_scaled)[0, 1] # Stacked input
        step = np.concatenate([x_scaled[0], [mlp_pred]]).astype(np.float32)
        self.window.append(step)
        self._steps += 1

        if self._steps < self.warmup_steps or len(self.window) < self.window_len:
            return None  # warming up
 
        window = np.stack(self.window)[None]  # (1, T, F)
        probability = float(prediction_windows(self.model, window, self.device)[0])
        smoothed = self.ema.update(probability)
        self.last_probability, self.last_smoothed = probability, smoothed
 
        if label is not None:
            self._learn(window[0], label)
 
        return probability, smoothed
 
    def _learn(self, window, label):
        self.replay.append((window.copy(), float(label)))
        self._labels_since_update += 1
        if self._labels_since_update < self.update_every or len(self.replay) < self.update_every:
            return
 
        xs = torch.tensor(np.stack([w for w, _ in self.replay]), dtype = torch.float32, device = self.device)
        ys = torch.tensor([l for _, l in self.replay], dtype = torch.float32, device = self.device)
 
        self.model.train()
        loss = self.loss_fn(self.model(xs), ys)
        self.optimiser.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        self.optimiser.step()
        self._labels_since_update = 0
 
    def save(self, path):
        torch.save({
            'model_state': self.model.state_dict(),
            'input_size': len(self.feature_columns) + 1,
            'hidden_size': self.model.hidden_size,
            'num_layers': self.model.num_layers,
            'window_len': self.window_len,
            'num_eeg_channels': self.num_eeg_channels,
        }, path)



    @classmethod
    # kwargs means varying number of parameters
    def load(cls, path, mlp_path, scaler_path, imputer_path, **kwargs):
        return cls(mlp_path, scaler_path, imputer_path, lstm_path = path, **kwargs)

if __name__ == "__main__":
    # home_tested_datapath = 'data/home_tested_data/23_07_2026_Test'
    # eeg_df, ecg_df, gaze_df, nback_df = load_home_tested_data(home_tested_datapath)
    # combined_df = combine_home_tested_data(eeg_df, ecg_df, gaze_df, nback_df)

    # median_reaction_time = combined_df['Reaction Time (Correct Targets)'].median()

    # learner = ContinuousLearning(
    #     mlp_path = 'models/fine_tuned_home_model.pkl',
    #     scaler_path = 'models/master_data_scaler.pkl',
    #     imputer_path = 'models/master_data_imputer.pkl',
    #     num_eeg_channels = 8
    # )

    # for _, row in combined_df.iterrorws():
    #     label = int(row['Reaction Time (Correct Targets)'] > median_reaction_time)
    #     prediction = learner.observe(row, label = label)
    #     print(f"Predicted P(high load) = {prediction:.3f} | actual label = {label}")
 
    # learner.save('models/continuous_lstm.pt')
    train_home_lstm(home_root = HOME_DATA_ROOT, exclude_sessions = EXCLUDE_SESSIONS)