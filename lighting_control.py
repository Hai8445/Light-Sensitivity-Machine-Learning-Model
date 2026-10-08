import csv
import os
from datetime import time as time
import numpy as np

# Define Parameters
LUX_MIN, LUX_MAX = 300, 750
CCT_MIN, CCT_MAX = 2700, 6500

HIGH_LOAD = 'High_Load'
FATIGUE = 'Fatigue'
RELAXED = 'Relaxed'
NOMINAL = 'Nominal'

class LightingMapper:
    def __init__(self, default_cct = 4000, default_lux = 500):
        self.cct, self.lux = self.clamp(default_cct, default_lux)

    @staticmethod
    def clamp(cct, lux):
        return float(np.clip(cct, CCT_MIN, CCT_MAX)), float(np.clip(lux, LUX_MIN, LUX_MAX))
 
    def set(self, cct, lux):
        self.cct, self.lux = self.clamp(cct, lux)
        return self.cct, self.lux
 
    def current(self):
        return self.cct, self.lux

class Classifier:
    def __init__(self, high_threshold = 0.65, low_threshold = 0.35, margin = 0.05, confirm_ticks = 5, min_dwell_seconds = 60):
        self.high_threshold = high_threshold
        self.low_threshold = low_threshold
        self.margin = margin
        self.confirm_ticks = confirm_ticks
        self.min_dwell_seconds = min_dwell_seconds

        self.state = NOMINAL
        self._candidate = None
        self._candidate_count = 0
        self._last_change = None

    def _raw_state(self, probability):
        high_threshold = self.high_threshold - (self.margin if self.state == HIGH_LOAD else 0)
        low_threshold = self.low_threshold + (self.margin if self.state == RELAXED else 0)

        if probability >= high_threshold:
            return HIGH_LOAD
        if probability <= low_threshold:
            return RELAXED
        else:
            return NOMINAL

    def update(self, probability, now):
        raw = self._raw_state(probability)
        if raw == self.state:
            self._candidate = None
            self._candidate_count = 0

            return self.state, False
        
        if raw == self._candidate:
            self._candidate_count +=1
        else:
            self._candidate = raw
            self._candidate_count = 1

        dwell_ok = self._last_change is None or (now - self._last_change) >= self.min_dwell_seconds
        if self._candidate_count >= self.confirm_ticks and dwell_ok:
            self.state = raw
            self._last_change = now
            self._candidate = None
            self._candidate_count = 0

            return self.state, True

        return self.state, False

class LightingRules:
    def __init__(self, high_load_cct_threshold = 5000,
                high_load_cct_target = 5000,
                fatigue_lux_increase = 0.15,
                relax_cct = 3000,
                relax_lux_decrease = 0.20,
                relax_after = time(15, 0)):
        self.high_load_cct_threshold = high_load_cct_threshold
        self.high_load_cct_target = high_load_cct_target
        self.fatigue_lux_increase = fatigue_lux_increase
        self.relax_cct = relax_cct
        self.relax_lux_decrease = relax_lux_decrease
        self.relax_after = relax_after

    def decide(self, state, current_cct, current_lux, wall_time, occupancy = True):
        if not occupancy:
            return None

        if state == HIGH_LOAD and current_cct < self.high_load_cct_threshold:
            new_cct, new_lux = self.high_load_cct_target, current_lux
        elif state == FATIGUE:
            new_cct, new_lux = current_cct, current_lux * (1 + self.fatigue_lux_increase)
        elif state == RELAXED and wall_time.time() > self.relax_after:
            new_cct, new_lux = self.relax_cct, current_lux * (1 - self.relax_lux_decrease)
            
        else:
            return None

        return LightingMapper.clamp(new_cct, new_lux)

class OverrideHandler:
    def __init__(self, suspend_minutes = 10, log_path = 'data/lighting_overrides.csv'):
        self.suspend_seconds = suspend_minutes * 60
        self.log_path = log_path
        self._suspend_until = None

    def is_suspended(self, now):
        return self._suspend_until is not None and now < self._suspend_until

    def register(self, now, wall_time, manual_cct, manual_lux, baseline_probability = None, baseline_state = None):
        self._suspend_until = now + self.suspend_seconds
        os.makedirs(os.path.dirname(self.log_path) or '.', exist_ok = True)
        new_file = not os.path.exists(self.log_path)

        with open(self.log_path, 'a', newline = '') as f:
            writer = csv.writer(f)
            if new_file:
                writer.writerow(['timestamp', 'baseline_smoothed_probability', 'baseline_state', 'manual_cct', 'manual_lux'])

            writer.writerow([wall_time.isoformat(), baseline_probability, baseline_state, manual_cct, manual_lux])