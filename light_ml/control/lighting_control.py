import csv
import os
from datetime import time as time
import numpy as np

# Define Parameters
LUX_MIN, LUX_MAX = 300, 750
# Luminaire range is 3000 to 5000 K (was 2700 to 6500 K)
CCT_MIN, CCT_MAX = 3000, 5000

HIGH_LOAD_CCT_THRESHOLD = 5000
HIGH_LOAD_CCT_TARGET = 5000
FATIGUE_INCREASE_LUX = 0.15 

RELAX_CCT = 3000
RELAX_LUX_DECREASE = 0.15
RELAX_AFTER = time(15, 0)

DEFAULT_CCT = 4000
DEFAULT_LUX = 500
OVERRIDE_SUSPEND_MINUTES = 10 

HIGH_THRESHOLD = 0.30   
LOW_THRESHOLD = 0.00

MARGIN = 0.05
CONFIRM_TICKS = 30
MIN_DWELL_SECONDS = 60

HIGH_LOAD = 'High_Load'
FATIGUE = 'Fatigue'
RELAXED = 'Relaxed'
NOMINAL = 'Nominal'

class LightingMapper:
    def __init__(self, default_cct = DEFAULT_CCT, default_lux = DEFAULT_LUX):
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
    def __init__(self, high_threshold = HIGH_THRESHOLD, low_threshold = LOW_THRESHOLD, margin = MARGIN, confirm_ticks = CONFIRM_TICKS, min_dwell_seconds = MIN_DWELL_SECONDS):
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
    def __init__(self, high_load_cct_threshold = HIGH_LOAD_CCT_THRESHOLD,
                high_load_cct_target = HIGH_LOAD_CCT_TARGET,
                fatigue_lux_increase = FATIGUE_INCREASE_LUX,
                relax_cct = RELAX_CCT,
                relax_lux_decrease = RELAX_LUX_DECREASE,
                relax_after = RELAX_AFTER):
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