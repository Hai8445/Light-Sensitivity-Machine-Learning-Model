import argparse
import contextlib
import io
from collections import Counter
from datetime import timedelta
from pathlib import Path

import numpy as np

from light_ml.config import NUM_EEG_CHANNELS, HOME_DATA_ROOT, validate_session_name

def replay_session(session_path, mlp_path, scaler_path, imputer_path, lstm_path, window_size = 1):
    from light_ml.data_preprocessing.dataset import load_home_tested_data
    from light_ml.modelling.lstm import ContinuousLearning
    from light_ml.pipeline.live_data_pipeline import LiveFeaturePipeline

    eeg_df, ecg_df, gaze_df, nback_df = load_home_tested_data(session_path, num_eeg_channels = NUM_EEG_CHANNELS)

    learner = ContinuousLearning(mlp_path = mlp_path, scaler_path = scaler_path, imputer_path = imputer_path, lstm_path = lstm_path, num_eeg_channels = NUM_EEG_CHANNELS)
    pipeline = LiveFeaturePipeline(learner, num_eeg_channels = NUM_EEG_CHANNELS, window_size = window_size)

    eeg_channels = [f'EEG_Channel_{i}' for i in range(NUM_EEG_CHANNELS)]
    t0_datetime = eeg_df['datetime'].min()
    eeg_t = (eeg_df['unix_time'] - eeg_df['unix_time'].iloc[0]).values
    eeg_values = eeg_df[eeg_channels].values
    ecg_t = (ecg_df['lsl_time'] - ecg_df['lsl_time'].min()).values
    ecg_values = ecg_df['ekg_mv'].values
    gaze_t = (gaze_df['datetime'] - t0_datetime).dt.total_seconds().values
    gaze_values = gaze_df[['gaze_x_norm', 'gaze_y_norm', 'left_pupil_mm', 'right_pupil_mm']].values
    nback = nback_df.dropna(subset = ['Reaction Time (Correct Targets)'])
    nback_t = (nback['datetime'] - t0_datetime).dt.total_seconds().values
    nback_values = nback['Reaction Time (Correct Targets)'].values

    smoothed_values = []
    tick_times = []
    i_eeg = i_ecg = i_gaze = i_nback = 0
    for tick in np.arange(window_size, eeg_t[-1], window_size):
        while i_eeg < len(eeg_t) and eeg_t[i_eeg] < tick:
            pipeline.push_eeg_sample(eeg_t[i_eeg], eeg_values[i_eeg])
            i_eeg += 1
        while i_ecg < len(ecg_t) and ecg_t[i_ecg] < tick:
            pipeline.push_ecg_sample(ecg_t[i_ecg], ecg_values[i_ecg])
            i_ecg += 1
        while i_gaze < len(gaze_t) and gaze_t[i_gaze] < tick:
            pipeline.push_gaze_sample(gaze_t[i_gaze], *gaze_values[i_gaze])
            i_gaze += 1
        while i_nback < len(nback_t) and nback_t[i_nback] < tick:
            pipeline.push_nback_event(nback_t[i_nback], nback_values[i_nback])
            i_nback += 1

        # The pipeline prints every tick, silence it here
        with contextlib.redirect_stdout(io.StringIO()):
            result = pipeline._process_tick(tick, wall_time = t0_datetime.to_pydatetime(warn = False) + timedelta(seconds = float(tick)))
        if result is not None:
            smoothed_values.append(result[1])  # (probability, smoothed, state, cct, lux, lighting_changed)
            tick_times.append(float(tick))

    return {'ticks': np.array(tick_times), 'smoothed': np.array(smoothed_values), 'event_t': nback_t, 'event_rt': nback_values}


def simulate_states(values, high_threshold, low_threshold, **classifier_kwargs):
    from light_ml.control.lighting_control import Classifier

    classifier = Classifier(high_threshold = high_threshold, low_threshold = low_threshold, **classifier_kwargs)
    time_in_state = Counter()
    changes = 0
    for t, value in enumerate(values):  # one tick = one second
        state, changed = classifier.update(value, t)
        time_in_state[state] += 1
        changes += int(changed)

    return time_in_state, changes


def suggest_thresholds(session_values, high_pct = 80, low_pct = 20, margin = 0.05, confirm_ticks = 5, min_dwell_seconds = 60):
    # FIX 20: warn if sessions give (almost) the same values, which usually means the same recording is in several folders
    names = list(session_values)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = session_values[names[i]], session_values[names[j]]
            if len(a) == len(b) and np.allclose(a, b, atol = 0.01):
                print(f"Warning: {names[i]} and {names[j]} give almost identical values. Check they are not the same recording, "
                      "otherwise the thresholds below describe one session, not several.")

    all_values = np.concatenate(list(session_values.values()))
    high = float(np.percentile(all_values, high_pct))
    low = float(np.percentile(all_values, low_pct))

    print("\nPer session smoothed P(high load)")
    print(f"{'session':<28}{'ticks':>7}{'min':>8}{'p20':>8}{'median':>8}{'p80':>8}{'max':>8}")
    medians = []
    for name, values in session_values.items():
        p20, med, p80 = np.percentile(values, [20, 50, 80])
        medians.append(med)
        print(f"{name:<28}{len(values):>7}{values.min():>8.3f}{p20:>8.3f}{med:>8.3f}{p80:>8.3f}{values.max():>8.3f}")

    print(f"\nPooled over {len(all_values)} ticks: p{low_pct} = {low:.3f}, median = {np.median(all_values):.3f}, p{high_pct} = {high:.3f}")
    print(f"Suggested thresholds: low_threshold = {low:.2f}, high_threshold = {high:.2f}")

    if high - low < 4 * margin:
        print(f"Warning: the gap ({high - low:.2f}) is small next to the hysteresis margin ({margin}), "
              "Nominal will barely be reachable. Try wider percentiles or a smaller margin.")

    spread = max(medians) - min(medians) if len(medians) > 1 else 0
    if spread > 0.15:
        print(f"Warning: session medians differ by {spread:.2f}. One global pair of thresholds won't suit every session, "
              "consider thresholds from a running percentile of each user's own recent values.")

    print("\nWhat these thresholds would do (StateClassifier defaults for confirm ticks and minimum dwell time)")
    print(f"{'session':<28}{'High_Load':>10}{'Nominal':>10}{'Relaxed':>10}{'changes':>9}{'per hour':>10}")
    for name, values in session_values.items():
        time_in_state, changes = simulate_states(values, high, low, margin = margin, confirm_ticks = confirm_ticks, min_dwell_seconds = min_dwell_seconds)
        total = max(len(values), 1)
        hours = total / 3600
        print(f"{name:<28}"
              f"{time_in_state['High_Load'] / total:>10.0%}{time_in_state['Nominal'] / total:>10.0%}{time_in_state['Relaxed'] / total:>10.0%}"
              f"{changes:>9}{changes / hours if hours else 0:>10.1f}")

    return low, high

def drop_duplicate_sessions(session_data, atol = 0.01):
    kept, dropped = {}, []
    for name, data in session_data.items():
        duplicate_of = next((k for k, d in kept.items()
                             if len(d['smoothed']) == len(data['smoothed']) and np.allclose(d['smoothed'], data['smoothed'], atol = atol)), None)
        if duplicate_of is not None:
            dropped.append((name, duplicate_of))
            continue
        kept[name] = data

    return kept, dropped


def wilson_interval(successes, total, z = 1.96):
    if total == 0:
        return float('nan'), float('nan')
    p = successes / total
    centre = (p + z ** 2 / (2 * total)) / (1 + z ** 2 / total)
    half = z * np.sqrt(p * (1 - p) / total + z ** 2 / (4 * total ** 2)) / (1 + z ** 2 / total)
    return centre - half, centre + half


def auc_confidence(smoothed, slow, groups, n_boot = 1000, n_perm = 1000, seed = 0):
    from sklearn.metrics import roc_auc_score

    rng = np.random.default_rng(seed)
    observed = roc_auc_score(slow, smoothed)
    unique_groups = np.unique(groups)
    by_group = {g: np.flatnonzero(groups == g) for g in unique_groups}

    # With 5 or more independent sessions, resample whole sessions (events in one session are not independent).
    # With fewer, resample events, which is optimistic because events close in time are alike.
    by_session = len(unique_groups) >= 5
    boot = []
    for _ in range(n_boot):
        if by_session:
            chosen = rng.choice(unique_groups, len(unique_groups))
            idx = np.concatenate([by_group[g] for g in chosen])
        else:
            idx = rng.integers(0, len(slow), len(slow))
        if len(np.unique(slow[idx])) < 2:
            continue
        boot.append(roc_auc_score(slow[idx], smoothed[idx]))
    low, high = np.percentile(boot, [2.5, 97.5])

    permuted = np.array([roc_auc_score(rng.permutation(slow), smoothed) for _ in range(n_perm)])
    p_value = (1 + np.sum(permuted >= observed)) / (1 + n_perm)

    return observed, low, high, p_value, by_session

def event_pairs(session_data):
    smoothed_at_event, slow, groups = [], [], []
    for name, data in session_data.items():
        ticks, smoothed, event_t, event_rt = data['ticks'], data['smoothed'], data['event_t'], data['event_rt']
        if len(ticks) == 0 or len(event_rt) == 0:
            continue
        median_rt = np.median(event_rt)
        for t_event, rt in zip(event_t, event_rt):
            idx = np.searchsorted(ticks, t_event, side = 'right') - 1
            if idx < 0:
                continue  # response happened during warm-up
            smoothed_at_event.append(smoothed[idx])
            slow.append(int(rt > median_rt))
            groups.append(name)

    return np.array(smoothed_at_event), np.array(slow), np.array(groups)


def evaluate_against_labels(session_data, margin = 0.05, confirm_ticks = 5, min_dwell_seconds = 60, min_events = 30, max_false_alarm = 0.10):
    smoothed, slow, groups = event_pairs(session_data)
    print("\nAgainst the reaction-time labels (slow = above the session median)")
    if len(smoothed) == 0 or len(np.unique(slow)) < 2:
        print("Not enough labelled events to evaluate.")
        return None

    fast = 1 - slow
    print(f"Events: {len(smoothed)} ({slow.mean():.0%} slow)")
    if len(smoothed) < min_events:
        print(f"Warning: only {len(smoothed)} events, the table below is very noisy. Use more sessions.")

    auc, auc_low, auc_high, p_value, by_session = auc_confidence(smoothed, slow, groups)
    unit = "sessions" if by_session else "events"
    print(f"AUC of smoothed P(high load) against slow reactions: {auc:.3f}  (95% CI {auc_low:.2f} to {auc_high:.2f}, "
          f"bootstrap over {unit}; permutation p = {p_value:.3f}; 0.5 = chance)")
    if not by_session:
        print("Note: fewer than 5 independent sessions, so the interval resamples events and is on the optimistic side.")
    if auc_low <= 0.5:
        print("Verdict: cannot rule out that the model has no real signal. More independent sessions are needed before trusting any threshold.")
    elif auc_low < 0.6:
        print("Verdict: some evidence of a real signal, but it is weak. Thresholds will respond to load only a little.")
    else:
        print("Verdict: clear evidence of a real signal.")

    all_values = np.concatenate([data['smoothed'] for data in session_data.values()])
    candidates = np.unique(np.round(np.percentile(all_values, np.arange(5, 100, 5)), 3))

    def share(mask):
        return mask.mean() if len(mask) else float('nan')

    print(f"\n{'threshold':>9} | {'HIGH_LOAD if >= t:':<20}{'slow caught':>12}{'fast flagged':>13}{'slow share':>11} | "
          f"{'RELAXED if <= t:':<18}{'fast caught':>12}{'slow flagged':>13}{'fast share':>11}")
    
    for t in candidates:
        above, below = smoothed >= t, smoothed <= t
        print(f"{t:>9.3f} | {'':<20}{share(above[slow == 1]):>12.0%}{share(above[slow == 0]):>13.0%}{share(slow[above]) if above.any() else float('nan'):>11.0%} | "
              f"{'':<18}{share(below[slow == 0]):>12.0%}{share(below[slow == 1]):>13.0%}{share(fast[below]) if below.any() else float('nan'):>11.0%}")

    def pick(thresholds, hit_rate, false_alarm_rate, prefer_low):
        ok = [t for t in thresholds if false_alarm_rate(t) <= max_false_alarm]
        if not ok:
            print(f"Warning: no threshold keeps false alarms under {max_false_alarm:.0%}, using the strictest one.")
            return thresholds[-1] if prefer_low else thresholds[0]
        return min(ok, key = lambda t: -hit_rate(t))

    high_thresholds = sorted(candidates)
    best_high = pick(high_thresholds,
                     lambda t: share((smoothed >= t)[slow == 1]), lambda t: share((smoothed >= t)[slow == 0]), prefer_low = False)
    best_low = pick(sorted(candidates, reverse = True),
                    lambda t: share((smoothed <= t)[slow == 0]), lambda t: share((smoothed <= t)[slow == 1]), prefer_low = True)

    print(f"\nLabel-based suggestion (false alarms capped at {max_false_alarm:.0%}): "
          f"low_threshold = {best_low:.2f}, high_threshold = {best_high:.2f}")
    n_slow, n_fast = int((slow == 1).sum()), int((slow == 0).sum())
    for label, hits, total, miss, miss_total in [
        (f"High_Load at >= {best_high:.2f}", int(((smoothed >= best_high) & (slow == 1)).sum()), n_slow, int(((smoothed >= best_high) & (slow == 0)).sum()), n_fast),
        (f"Relaxed at <= {best_low:.2f}", int(((smoothed <= best_low) & (slow == 0)).sum()), n_fast, int(((smoothed <= best_low) & (slow == 1)).sum()), n_slow)]:
        h_low, h_high = wilson_interval(hits, total)
        m_low, m_high = wilson_interval(miss, miss_total)
        print(f"  {label}: catches {hits}/{total} ({hits / max(total, 1):.0%}, 95% CI {h_low:.0%} to {h_high:.0%}), "
              f"false alarms {miss}/{miss_total} ({miss / max(miss_total, 1):.0%}, 95% CI {m_low:.0%} to {m_high:.0%})")
    if best_low >= best_high:
        print("Warning: the low threshold is not below the high one, the labels don't support two separate states. "
              "Use the table to pick them by hand, or lower --max-false-alarm.")
        return best_low, best_high

    print(f"What that does with confirm_ticks = {confirm_ticks}, min_dwell = {min_dwell_seconds:.0f}s")
    print(f"{'session':<28}{'High_Load':>10}{'Nominal':>10}{'Relaxed':>10}{'changes':>9}{'per hour':>10}")
    for name, data in session_data.items():
        values = data['smoothed']
        time_in_state, changes = simulate_states(values, best_high, best_low, margin = margin, confirm_ticks = confirm_ticks, min_dwell_seconds = min_dwell_seconds)
        total = max(len(values), 1)
        hours = total / 3600
        print(f"{name:<28}"
              f"{time_in_state['High_Load'] / total:>10.0%}{time_in_state['Nominal'] / total:>10.0%}{time_in_state['Relaxed'] / total:>10.0%}"
              f"{changes:>9}{changes / hours if hours else 0:>10.1f}")

    print("\nThese events were also used to train the model, so the hit rates are optimistic. "
          "Rerun on sessions the model has not seen before choosing final values.")

    return best_low, best_high


def main():
    parser = argparse.ArgumentParser(description = "Suggest StateClassifier thresholds from replayed home sessions")
    parser.add_argument('--home-root', default = HOME_DATA_ROOT)
    parser.add_argument('--include', nargs = '*', default = None, help = "only replay these session folder names")
    parser.add_argument('--exclude', nargs = '*', default = [], help = "skip these session folder names")
    parser.add_argument('--high-pct', type = float, default = 80)
    parser.add_argument('--low-pct', type = float, default = 20)
    # FIX 20: try other confirmation / dwell settings to see their effect on changes per hour
    parser.add_argument('--max-false-alarm', type = float, default = 0.10, help = "largest share of the opposite group a threshold may flag")
    parser.add_argument('--confirm-ticks', type = int, default = 5)
    parser.add_argument('--min-dwell', type = float, default = 60)
    parser.add_argument('--mlp', default = 'models/master_data_model.pkl')
    parser.add_argument('--scaler', default = 'models/master_data_scaler.pkl')
    parser.add_argument('--imputer', default = 'models/master_data_imputer.pkl')
    parser.add_argument('--lstm', default = 'models/home_lstm.pt')
    args = parser.parse_args()

    sessions = sorted(p for p in Path(args.home_root).iterdir() if p.is_dir())
    if args.include:
        sessions = [p for p in sessions if p.name in args.include]
    sessions = [p for p in sessions if p.name not in args.exclude]

    session_values = {}
    session_data = {} 
    for session in sessions:
        issue = validate_session_name(session.name)
        if issue:
            print(f"Warning: {issue}")
            
        print(f"Replaying {session.name}")
        try:
            result = replay_session(str(session), args.mlp, args.scaler, args.imputer, args.lstm)
            values = result['smoothed']
        except Exception as err:  # incomplete session
            print(f"Skipping session {session.name}: {err}")
            continue
        if len(values) == 0:
            print(f"Skipping session {session.name}: no predictions (too short)")
            continue
        session_values[session.name] = values
        session_data[session.name] = result

    if not session_values:
        print("No sessions could be replayed.")
        return

    session_data, dropped = drop_duplicate_sessions(session_data)
    for name, original in dropped:
        print(f"Note: {name} gives the same values as {original}, counted once.")
    session_values = {name: data['smoothed'] for name, data in session_data.items()}

    suggest_thresholds(session_values, args.high_pct, args.low_pct, confirm_ticks = args.confirm_ticks, min_dwell_seconds = args.min_dwell)
    evaluate_against_labels(session_data, confirm_ticks = args.confirm_ticks, min_dwell_seconds = args.min_dwell, max_false_alarm = args.max_false_alarm)


if __name__ == "__main__":
    main()