"""
=============================================================================
LIGHTING STUDY — Task Battery | Tobii Pro | Spacebar responses | Excel output
=============================================================================
Response keys:
  PVT       — SPACE (respond to counter)
  N-back    — SPACE (target match) / no press (non-target)
  Stroop Go/No-Go — SPACE = GO (press when ink colour matches the GO colour)
                    No press = NO-GO (withhold when ink colour is a NO-GO colour)
                    GO colour is explained only in the instructions screen —
                    no per-trial colour cue is shown, so it must be remembered
                    Measures: inhibitory control, interference effect, commission errors
  Reading   — A / B / C / D for multiple-choice questions

  NOTE: The subjective questionnaires (PANAS mood, KSS sleepiness, NASA-TLX
  workload, Lighting comfort ratings) have been REMOVED from this on-screen
  battery. They are completed on paper instead — print
  Questionnaires_PaperVersion.docx and hand it to the participant at the
  appropriate point in the session.

PAUSE / NAVIGATION (NEW):
  Pressing ESC at any point no longer ends the session. Instead it opens a
  PAUSE MENU with three choices:
     SPACE = Continue exactly where you left off
     T     = Task Menu — jump straight to any task
     Q     = Quit (asks for confirmation, then saves and exits)
  A Task Menu is also offered automatically at the end of every task
  (SPACE = next task, T = Task Menu, Q = Quit, P = open the Pause Menu),
  so the researcher/participant can choose to move on, replay a task, jump
  ahead, or drop into the same pause hub from that screen too.
  Inside the Task Menu itself, G = Go back — returns to whichever screen
  opened it (the Pause Menu or the end-of-task screen) without picking a
  task.

PRACTICE (NEW):
  Before each task's real, recorded run, the participant gets a short
  practice round of that same task (30 s for PVT; 12 trials for N-back and
  Stroop; one short practice passage for Reading). Practice trials are not
  written to the output workbook and do not send EEG/Tobii event markers —
  only the real run afterwards is recorded.

The task timestamp CSV uses system-local time under its historical 'UK Time'
header, alongside elapsed seconds since PsychoPy loaded. Other timestamped
outputs use UK local time (Europe/London — automatically handles GMT/BST).

A webcam recording of the participant is captured continuously from the
start of the session (calibration) to the end, and saved as an .mp4 file
alongside the other outputs.

Output files written to /data/:
  *_TASK_TIMESTAMPS.csv — session, calibration, practice, task, pause and rest milestones
  *_GAZE_TRACKING.xlsx — clean workbook containing the continuous gaze stream
  *_SUMMARY.xlsx       — separate task performance workbook with sheets:
                           - Summary (all high-level computed outcome metrics)
                           - PVT_raw
                           - NBACK_raw
                           - STROOP_raw
                           - READING_raw
                           (Questionnaires are on paper — see note above —
                            so there is no QUESTIONNAIRES sheet any more.)
  *_WEBCAM.mp4          — continuous webcam video recording of the session
  *_LUMINAIRE_LOG.csv   — every EnOcean command sent / Unit Status received
  *_PERTURBATION_SCHEDULE.csv — light steps for this day (P_Perturbation only)
  PARTICIPANT_REGISTER.csv    — one row per run: participant, day, condition

DAYS AND CONDITIONS:
  Session 1 (Day 1): C1_Standard, C2_Personalised, P_Perturbation
  Session 2 (Day 2): C2R_Personalised_Replay, C3_VTL_Biodynamic, P_Perturbation
  A run whose files already exist gets a _run2, _run3 … suffix instead of
  overwriting. Unusual session/condition combinations ask for confirmation.

PERTURBATION BLOCK (P_Perturbation):
  3 CCT × 3 illuminance-level grid (enocean_lighting.py). Day 1 = 4 steps,
  Day 2 = 5 steps, so each participant experiences all 9 settings. Each step:
    light change → 30 s settle (fixation) → 3 min mental arithmetic → ratings
  (brightness, colour, comfort, acceptability, KSS).
  LIGHT_MODE = 'manual': the researcher sets each step in LIGHT ADMIN when
    prompted in the Coder output window and presses F12 (needs MANUAL_TABLE
    filled in enocean_lighting.py). The script checks the luminaire's reported
    CCT when it can and logs the time of every change.
  LIGHT_MODE = 'auto': the script sets the light over the EnOcean stick (needs
    the stick paired with the luminaire + lavigo_calibration.csv) and stops the
    block if the luminaire does not confirm the change.
  CLOSE DOLPHINVIEW before running — only one program can use the stick.
=============================================================================
"""

# =============================================================================
# IMPORTS
# =============================================================================
import datetime
from psychopy import visual, core, event, gui, logging

global_clock = core.Clock()
SESSION_START_TIME = datetime.datetime.now().astimezone()

from psychopy.hardware import keyboard
import tobii_research as tr
import random, os, csv, math, statistics, threading, time
import openpyxl
from openpyxl.styles import (Font, PatternFill, Alignment, Border, Side, numbers)
from openpyxl.utils import get_column_letter
from zoneinfo import ZoneInfo

try:
    import cv2
    CV2_AVAILABLE = True
except ImportError:
    CV2_AVAILABLE = False
    print('[WARNING] opencv-python (cv2) not installed — webcam recording disabled.')

try:
    from pylsl import StreamInfo, StreamOutlet
    LSL_AVAILABLE = True
except ImportError:
    LSL_AVAILABLE = False
    print('[WARNING] pylsl not installed — LSL marker streaming disabled. '
          'Install with: pip install pylsl')

try:
    import enocean_lighting as el          # Lavigo control via EnOcean USB stick
    ENOCEAN_MODULE_AVAILABLE = el.SERIAL_AVAILABLE
except ImportError:
    ENOCEAN_MODULE_AVAILABLE = False
    print('[WARNING] enocean_lighting.py not found next to this script — '
          'luminaire control/logging disabled.')

# =============================================================================
# CONFIGURATION
# =============================================================================
TOBII_DUMMY_MODE      = False
USE_PARALLEL_PORT     = False
PARALLEL_PORT_ADDRESS = 0x0378

SCREEN_NUMBER         = 1
FULLSCREEN            = True
BACKGROUND_COLOR      = '#1a1a1a'
TEXT_COLOR            = 'white'
FONT                  = 'Arial'
MONITOR_WIDTH_CM      = 53.0
MONITOR_DIST_CM       = 60.0

PVT_DURATION          = 300     # 5 min
NBACK_DURATION        = 300     # 5 min
STROOP_DURATION       = 300     # 5 min

NBACK_LEVEL           = 2
NBACK_STIM_DUR        = 0.5
NBACK_ISI             = 1.5
NBACK_LETTERS         = list('BCDFGHJKLMNPQRSTVWXYZ')

STROOP_STIM_DUR       = 1.0
STROOP_ISI            = 0.8
STROOP_GO_COLOR       = 'RED'

PVT_MIN_ISI           = 2.0
PVT_MAX_ISI           = 10.0

# ── Practice rounds (before each task's real, recorded run) ─────────────
# Before each task's real, recorded run, a short practice round is run so
# the participant can try the task before the real version starts. Practice
# data is NOT written to the output workbook and does NOT trigger EEG/Tobii
# event markers.
PRACTICE_PVT_DURATION   = 30    # sec — short practice block before the real 5-min PVT
PRACTICE_NBACK_TRIALS   = 12    # letters — vs 200 (duration-capped) in the real task
PRACTICE_STROOP_TRIALS  = 12    # trials — vs ~125 in the real task

# ── Webcam recording ─────────────────────────────────────────────────────
WEBCAM_ENABLED          = True   # set False to disable webcam recording entirely
WEBCAM_INDEX            = 1      # JLC 1080P USB webcam — 0 is usually the built-in camera,
                                  # 1 is usually the first external USB camera. Run
                                  # list_available_cameras() below if this doesn't match.
WEBCAM_FALLBACK_INDICES = [2, 3, 0]   # tried in order if WEBCAM_INDEX can't be opened
WEBCAM_FRAME_WIDTH      = 1920   # JLC 1080P native resolution
WEBCAM_FRAME_HEIGHT     = 1080
WEBCAM_FPS              = 30
WEBCAM_FOURCC           = 'mp4v'  # codec for the saved .mp4 file
WEBCAM_CAPTURE_FOURCC   = 'MJPG'  # capture format requested from the camera — most USB
                                  # webcams (incl. JLC 1080P) need MJPG to deliver 1080p@30fps

# ── Protocol / days / conditions ─────────────────────────────────────────
PROTOCOL_VERSION = 'v2_20min_reading_perturbation'   # change when the protocol changes
PERT_CONDITION   = 'P_Perturbation'
VALID_CONDITIONS = {
    '1': ['C1_Standard', 'C2_Personalised', PERT_CONDITION],
    '2': ['C2R_Personalised_Replay', 'C3_VTL_Biodynamic', PERT_CONDITION],
}
CONDITION_ROLE = {
    'C1_Standard':             'Standard office lighting (UK standard)',
    'C2_Personalised':         'Personalised — participant self-selects CCT and lux',
    'C2R_Personalised_Replay': 'Replay of the Day 1 personalised setting',
    'C3_VTL_Biodynamic':       'VTL biodynamic lighting',
    PERT_CONDITION:            'Perturbation block — scripted 3×3 CCT/lux steps',
}

# ── Luminaire (Waldmann Lavigo over EnOcean) ─────────────────────────────
# Port, luminaire ID and the CCT/lux grid are set in enocean_lighting.py.
ENOCEAN_ENABLED  = True     # log luminaire status in every condition

# ── Perturbation light control ───────────────────────────────────────────
LIGHT_MODE        = 'manual'   # 'manual' = researcher uses LIGHT ADMIN (now)
                               # 'auto'   = script controls the light (after pairing)
MANUAL_CONFIRM_KEY = 'f12'     # researcher: light has been changed
MANUAL_ACCEPT_KEY  = 'f11'     # researcher: accept despite a CCT mismatch warning
CCT_TOLERANCE_K    = 150       # reported vs target CCT tolerance
DIM_TOLERANCE_PCT  = 2.5       # auto mode: reported vs commanded dimming

# ── Perturbation step timing ─────────────────────────────────────────────
PERT_SETTLE_S    = 30       # fixation while the new light settles
PERT_ARITH_S     = 180      # mental arithmetic per step
PERT_PRACTICE_S  = 30       # arithmetic practice at the start of the block
PERT_NEUTRAL_S   = {'1': 0, '2': 300}   # neutral transition before step 1
                                        # (Day 2: 5 min after VTL; includes
                                        # instructions + practice)

# ── UK time ───────────────────────────────────────────────────────────────
UK_TZ = ZoneInfo("Europe/London")   # auto-handles GMT / BST

def uk_now_str():
    """Current UK local time as a string, millisecond precision."""
    return datetime.datetime.now(UK_TZ).strftime('%Y-%m-%d %H:%M:%S.%f')[:-3]

def uk_now_iso():
    """Current UK local time as a full ISO-8601 string with UTC offset."""
    return datetime.datetime.now(UK_TZ).isoformat()

class UKTimeLogFile(logging.LogFile):
    """Insert UK event time after PsychoPy's original timestamp column."""
    def __init__(self, *args, **kwargs):
        # Anchor the entry clock, not flush time: PsychoPy buffers log entries.
        before = logging.defaultClock.getTime()
        wall_time = datetime.datetime.now(datetime.timezone.utc)
        after = logging.defaultClock.getTime()
        self.utc_origin = wall_time - datetime.timedelta(
            seconds=(before + after) / 2
        )
        super().__init__(*args, **kwargs)

    def write(self, text):
        timestamp, separator, remainder = text.partition('\t')
        if not separator:
            return super().write(text)

        try:
            event_time = self.utc_origin + datetime.timedelta(
                seconds=float(timestamp)
            )
        except ValueError:
            return super().write(text)

        uk_time = event_time.astimezone(UK_TZ).isoformat(
            sep=' ', timespec='milliseconds'
        )
        super().write(f'{timestamp}\t{uk_time}\t{remainder}')

# =============================================================================
# TASK TIMESTAMPS LOG
# =============================================================================
# Keep the historical UK Time header, but record system-local wall time.
# Buffer startup events until participant details provide the output filename.
task_timestamps = [{
    'Event': 'PsychoPy session',
    'Phase': 'start',
    'UK Time': SESSION_START_TIME.strftime('%Y-%m-%d %H:%M:%S.%f')[:-3],
    'Elapsed (hh:mm:ss)': '00:00:00.000',
    'Global Clock (s)': 0.0,
}]
task_timestamps_file = None
task_timestamps_writer = None
task_timestamps_saved = 0
active_task_event = None
rest_event = None
pause_event = None


def log_task_timestamp(event, phase):
    """Record a milestone using elapsed seconds since PsychoPy loaded."""
    now = global_clock.getTime()
    task_timestamps.append({
        'Event': event,
        'Phase': phase,
        'UK Time': datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S.%f')[:-3],
        'Elapsed (hh:mm:ss)': (f'{int(now // 3600):02d}:'
                               f'{int((now % 3600) // 60):02d}:'
                               f'{now % 60:06.3f}'),
        'Global Clock (s)': round(now, 4),
    })
    if task_timestamps_file is not None:
        save_task_timestamps()


def save_task_timestamps():
    """Flush only new rows; opening the file also saves buffered startup rows."""
    global task_timestamps_file, task_timestamps_writer, task_timestamps_saved
    if task_timestamps_file is None:
        fp = filename_stem + '_TASK_TIMESTAMPS.csv'
        task_timestamps_file = open(fp, 'w', newline='', encoding='utf-8')
        task_timestamps_writer = csv.DictWriter(
            task_timestamps_file,
            fieldnames=['Event', 'Phase', 'UK Time', 'Elapsed (hh:mm:ss)',
                        'Global Clock (s)'],
        )
        task_timestamps_writer.writeheader()
        print(f'[Task Timestamps] → {fp}')
    task_timestamps_writer.writerows(task_timestamps[task_timestamps_saved:])
    task_timestamps_file.flush()
    task_timestamps_saved = len(task_timestamps)


def start_task_timestamp(task, practice):
    global active_task_event
    active_task_event = f'{task} — {"practice" if practice else "recorded"} task'
    log_task_timestamp(active_task_event, 'start')


def end_task_timestamp(phase='end'):
    global active_task_event
    if active_task_event is not None:
        log_task_timestamp(active_task_event, phase)
        active_task_event = None


DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')
os.makedirs(DATA_DIR, exist_ok=True)

# =============================================================================
# PARTICIPANT DIALOG
# =============================================================================
exp_info = {
    'Participant ID': '',
    'Session':        ['1', '2'],
    'Condition':      ['C1_Standard', 'C2_Personalised', 'C2R_Personalised_Replay',
                       'C3_VTL_Biodynamic', PERT_CONDITION],
    'Block':          ['A', 'B', 'C'],
    'Task version':   ['V1', 'V2'],
    'Date':           datetime.datetime.now().strftime('%Y-%m-%d'),
}
log_task_timestamp('Participant details dialog', 'start')
dlg = gui.DlgFromDict(exp_info, title='Lighting Study',
                      order=['Participant ID','Session','Condition',
                             'Block','Task version','Date'])
if not dlg.OK:
    core.quit()
log_task_timestamp('Participant details dialog', 'end')

exp_info['Participant ID'] = str(exp_info['Participant ID']).strip()
if not exp_info['Participant ID']:
    print('[ERROR] Participant ID is empty.'); core.quit()

# Check the condition belongs to this day; ask before running anything unusual.
if exp_info['Condition'] not in VALID_CONDITIONS[exp_info['Session']]:
    warn = gui.Dlg(title='Check session / condition')
    warn.addText(f"Condition {exp_info['Condition']} is not planned for "
                 f"Session {exp_info['Session']} (Day {exp_info['Session']}).")
    warn.addText('Expected: ' + ', '.join(VALID_CONDITIONS[exp_info['Session']]))
    warn.addText('Press OK to run anyway, or Cancel to go back.')
    warn.show()
    if not warn.OK:
        core.quit()

PERT_MODE = (exp_info['Condition'] == PERT_CONDITION)
DAY = exp_info['Session']

# Never overwrite an earlier run: add _run2, _run3 … if files already exist.
_base_stem = os.path.join(
    DATA_DIR,
    f"P{exp_info['Participant ID']}_S{exp_info['Session']}"
    f"_{exp_info['Condition']}_Block{exp_info['Block']}"
    f"_{exp_info['Task version']}_{exp_info['Date']}"
)
filename_stem, _run = _base_stem, 2
while any(os.path.exists(filename_stem + s) for s in
          ('_TASK_TIMESTAMPS.csv', '_SUMMARY.xlsx', '.log')):
    filename_stem = f'{_base_stem}_run{_run}'; _run += 1

# One row per run in a shared register, so each participant's days and
# conditions can be checked at a glance.
_reg_path = os.path.join(DATA_DIR, 'PARTICIPANT_REGISTER.csv')
_reg_new = not os.path.exists(_reg_path)
with open(_reg_path, 'a', newline='', encoding='utf-8') as _f:
    _w = csv.writer(_f)
    if _reg_new:
        _w.writerow(['Participant ID', 'Session (Day)', 'Condition', 'Condition role',
                     'Block', 'Task version', 'Date', 'Start time (UK)',
                     'Protocol version', 'Output file stem', 'Light mode'])
    _w.writerow([exp_info['Participant ID'], DAY, exp_info['Condition'],
                 CONDITION_ROLE.get(exp_info['Condition'], ''), exp_info['Block'],
                 exp_info['Task version'], exp_info['Date'],
                 SESSION_START_TIME.astimezone(UK_TZ).strftime('%H:%M:%S'),
                 PROTOCOL_VERSION, os.path.basename(filename_stem),
                 LIGHT_MODE if exp_info['Condition'] == PERT_CONDITION else ''])
save_task_timestamps()
UKTimeLogFile(filename_stem + '.log', level=logging.DATA)
logging.console.setLevel(logging.WARNING)
SESSION_START_UK = SESSION_START_TIME.astimezone(UK_TZ).strftime(
    '%Y-%m-%d %H:%M:%S.%f'
)[:-3]   # UK wall-clock time the session began

# =============================================================================
# EEG PARALLEL PORT
# =============================================================================
# Kept intact in case a parallel-port device is in use — now purely additive
# alongside the LSL marker stream below. Disabled unless USE_PARALLEL_PORT is
# set True at the top of the file.
if USE_PARALLEL_PORT:
    try:
        from psychopy import parallel
        port = parallel.ParallelPort(address=PARALLEL_PORT_ADDRESS)
        port.setData(0)
    except Exception as e:
        print(f'[WARNING] Parallel port: {e}')
        USE_PARALLEL_PORT = False

# =============================================================================
# LSL MARKER STREAM
# =============================================================================
# Every marker emitted by send_marker() is broadcast over LSL so external
# recorders/apps (EEG, EKG, XDF, etc.) can time-align to the task. Because an
# LSL stream has a single fixed channel_format, we publish TWO streams:
#   1. 'TriggerStream' (int32)  — numeric code only, matches repo convention
#      (source_id 'psychopy_eego_sync') for int-expecting receivers.
#   2. 'TriggerStreamLabels' (string) — "<code>:<LABEL>", e.g.
#      "20:PVT TASK START", for readable labels. Distinct source_id so it does
#      not collide with the int stream's identity.
# If pylsl is missing, this is a no-op and markers still reach the .log and the
# gaze Excel as before.
MARKER_LABELS = {
    20:  'PVT TASK START',
    21:  'PVT TASK END',
    101: 'PVT STIMULUS ONSET',
    30:  'NBACK TASK START',
    31:  'NBACK TASK END',
    201: 'NBACK TARGET',
    202: 'NBACK LURE',
    203: 'NBACK NON-TARGET',
    40:  'STROOP TASK START',
    41:  'STROOP TASK END',
    301: 'STROOP GO CONGRUENT',
    302: 'STROOP GO INCONGRUENT',
    303: 'STROOP NOGO CONGRUENT',
    304: 'STROOP NOGO INCONGRUENT',
    50:  'READING TASK START',
    51:  'READING TASK END',
    90:  'PAUSE START',
    91:  'PAUSE END',
    99:  'QUIT',
    62:  'LIGHT NEUTRAL',
    70:  'PERTURBATION BLOCK START',
    71:  'PERTURBATION BLOCK END',
    72:  'PERT SETTLE START',
    73:  'ARITHMETIC START',
    74:  'ARITHMETIC END',
    75:  'PERT RATINGS START',
    76:  'ARITHMETIC PROBLEM ONSET',
    77:  'MANUAL LIGHT CHANGE REQUESTED',
    78:  'LIGHT STEP FAILED',
}
if ENOCEAN_MODULE_AVAILABLE:
    MARKER_LABELS.update(el.setting_labels())   # 701–709 = 'LIGHT <CCT>K <lux>lx'

lsl_outlet_int = None
lsl_outlet_str = None
if LSL_AVAILABLE:
    # 1) Numeric stream — repo convention (int32), for int-expecting receivers.
    # Intern change 1:
    # LSL outlets so live_source.py can receive gaze and N-Back reaction times
    try:
        lsl_outlet_gaze = StreamOutlet(StreamInfo('GazeStream', 'Gaze', 4, 0, 'double64', 'psychopy_gaze'))
        print('[LSL] GazeStream online (gaze_x, gaze_y, left_pupil, right_pupil)')
    except Exception as e:
        print(f'[WARNING] LSL gaze outlet: {e}')

    try:
        lsl_outlet_nback = StreamOutlet(StreamInfo('NBackEvents', 'NBack', 1, 0, 'double64', 'psychopy_nback'))
        print('[LSL] NBackEvents online (reaction time ms)')
    except Exception as e:
        print(f'[WARNING] LSL N-back outlet: {e}')

    try:
        _int_info = StreamInfo('TriggerStream', 'Markers', 1,
                               channel_format='int32',
                               source_id='psychopy_eego_sync')
        _int_info.desc().append_child_value('marker_format', 'int code')
        lsl_outlet_int = StreamOutlet(_int_info)
        # Push an init sample — the first sample is often dropped while the
        # stream is still being discovered on the network.
        lsl_outlet_int.push_sample([0])
        print('[LSL] Marker stream online — TriggerStream / Markers (int32) / psychopy_eego_sync')
    except Exception as e:
        print(f'[WARNING] LSL int outlet: {e}')
        lsl_outlet_int = None
    # 2) String-label stream — "<code>:<LABEL>", for human-readable receivers.
    try:
        _str_info = StreamInfo('TriggerStreamLabels', 'Markers', 1,
                               channel_format='string',
                               source_id='psychopy_eego_sync_labels')
        _str_info.desc().append_child_value('marker_format', 'code:label')
        lsl_outlet_str = StreamOutlet(_str_info)
        lsl_outlet_str.push_sample(['DUMMY_INIT'])
        print('[LSL] Marker stream online — TriggerStreamLabels / Markers (string) / psychopy_eego_sync_labels')
    except Exception as e:
        print(f'[WARNING] LSL string outlet: {e}')
        lsl_outlet_str = None

def send_marker(code):
    code  = int(code)
    label = MARKER_LABELS.get(code, 'UNKNOWN')
    logging.data(f'EEG_MARKER:{code}  label={label}  t={global_clock.getTime():.4f}')
    gaze_state['event_marker'] = code
    if USE_PARALLEL_PORT:
        try:
            port.setData(code); core.wait(0.005); port.setData(0)
        except Exception as e:
            print(f'[WARNING] Parallel port marker {code} failed: {e}')
    if lsl_outlet_int is not None:
        try:
            lsl_outlet_int.push_sample([code])
        except Exception as e:
            print(f'[WARNING] LSL int marker {code} failed: {e}')
    if lsl_outlet_str is not None:
        try:
            lsl_outlet_str.push_sample([f'{code}:{label}'])
        except Exception as e:
            print(f'[WARNING] LSL string marker {code} failed: {e}')

# =============================================================================
# TOBII — CONNECT + CONTINUOUS RECORDING
# =============================================================================
gaze_state  = {'gaze_x':None,'gaze_y':None,'left_pupil':None,'right_pupil':None,
                'tobii_time':None,'psychopy_time':None,'task':'IDLE','event_marker':0}
gaze_buffer = []

def gaze_callback(gaze_data):
    try:
        lx,ly = gaze_data['left_gaze_point_on_display_area']
        rx,ry = gaze_data['right_gaze_point_on_display_area']
        ax = (lx+rx)/2 if (lx and rx) else None
        ay = (ly+ry)/2 if (ly and ry) else None
    except: ax=ay=None
    try:    lp=gaze_data['left_pupil_diameter'];  rp=gaze_data['right_pupil_diameter']
    except: lp=rp=None
    try:    tb=gaze_data['system_time_stamp']
    except: tb=None
    now=core.getTime()
    gaze_state.update({'gaze_x':ax,'gaze_y':ay,'left_pupil':lp,'right_pupil':rp,
                       'tobii_time':tb,'psychopy_time':now})
    gaze_buffer.append({
        'UK Time':uk_now_str(),
        'psychopy_time':round(now,5),'tobii_time_us':tb,
        'task':gaze_state['task'],'event_marker':gaze_state['event_marker'],
        'gaze_x_norm':round(ax,5) if ax else None,
        'gaze_y_norm':round(ay,5) if ay else None,
        'left_pupil_mm':round(lp,3) if lp else None,
        'right_pupil_mm':round(rp,3) if rp else None,
    })

    # Intern change 2:
    # Stream valid gaze samples live 
    if lsl_outlet_gaze is not None and all(v is not None and not math.isnan(v) for v in (ax, ay, lp, rp)):
        try:
            lsl_outlet_gaze.push_sample([ax, ay, lp, rp])
        except Exception:
            pass

    gaze_state['event_marker']=0

def get_gaze_snap():
    return {'gaze_x':gaze_state['gaze_x'],'gaze_y':gaze_state['gaze_y'],
            'left_pupil':gaze_state['left_pupil'],'right_pupil':gaze_state['right_pupil'],
            'gaze_t':gaze_state['psychopy_time']}

eyetracker = None
if not TOBII_DUMMY_MODE:
    found = tr.find_all_eyetrackers()
    if not found: print('[ERROR] No Tobii found. Set TOBII_DUMMY_MODE=True.'); core.quit()
    eyetracker = found[0]
    print(f'[Tobii] {eyetracker.model}  {eyetracker.address}')

def tobii_start():
    if eyetracker:
        eyetracker.subscribe_to(tr.EYETRACKER_GAZE_DATA, gaze_callback, as_dictionary=True)

def tobii_stop():
    if eyetracker:
        eyetracker.unsubscribe_from(tr.EYETRACKER_GAZE_DATA, gaze_callback)
    _save_separate_gaze_excel()

def _save_separate_gaze_excel():
    """Saves the high-resolution continuous eye tracking stream into its own separate workbook file."""
    if not gaze_buffer: return
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Continuous_Gaze_Stream"

    meta_keys = ['Participant ID','Session','Condition','Block','Task version','Date']
    data_keys = list(gaze_buffer[0].keys())
    headers = meta_keys + data_keys
    ws.append(headers)

    for row in gaze_buffer:
        meta_vals = [exp_info[k] for k in meta_keys]
        data_vals = [row[k] for k in data_keys]
        ws.append(meta_vals + data_vals)

    fp = filename_stem + '_GAZE_TRACKING.xlsx'
    wb.save(fp)
    print(f'[Tobii Data Saved Separately] Gaze tracking metrics exported to → {fp}')

# =============================================================================
# LUMINAIRE — EnOcean controller + this day's perturbation schedule
# =============================================================================
lavigo = None
pert_steps = []
if ENOCEAN_ENABLED and ENOCEAN_MODULE_AVAILABLE:
    try:
        lavigo = el.LavigoController(log_path=filename_stem + '_LUMINAIRE_LOG.csv',
                                     clock=global_clock.getTime)
        lavigo.start_polling()        # Unit Status every POLL_INTERVAL_S, all conditions
    except Exception as e:
        print(f'[WARNING] EnOcean stick not available: {e}')
        lavigo = None

if PERT_MODE:
    if not ENOCEAN_MODULE_AVAILABLE:
        print('[ERROR] enocean_lighting.py is needed for the perturbation block. Exiting.')
        core.quit()
    if LIGHT_MODE == 'auto':
        if lavigo is None:
            print('[ERROR] Auto light mode needs the EnOcean stick, which could not '
                  'be opened (is DolphinView still running?). Exiting.')
            core.quit()
        if lavigo.calibration is None:
            print('[ERROR] lavigo_calibration.csv not found — run '
                  '"enocean_lighting.py calibrate" first. Exiting.')
            lavigo.close(); core.quit()
    else:
        missing = el.manual_table_missing()
        if missing:
            print('[ERROR] MANUAL_TABLE in enocean_lighting.py is not filled in for: '
                  f'{missing}. Enter the LIGHT ADMIN light output (lm) and measured lux '
                  'for every setting first. Exiting.')
            if lavigo: lavigo.close()
            core.quit()
        if lavigo is None:
            print('[WARNING] EnOcean stick not open — manual changes cannot be '
                  'checked against the luminaire. Continuing.')
    pert_steps = el.perturbation_schedule(exp_info['Participant ID'])[DAY]
    with open(filename_stem + '_PERTURBATION_SCHEDULE.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['Participant ID', 'Day', 'Step', 'CCT (K)', 'Level',
                    'LIGHT ADMIN output (lm)', 'Measured lux (table)',
                    'Auto target lux', 'Marker', 'Light mode'])
        for i, (c, lv) in enumerate(pert_steps, 1):
            m = el.MANUAL_TABLE[(c, lv)]
            w.writerow([exp_info['Participant ID'], DAY, i, c, lv, m['output_lm'],
                        m['lux'], el.LUX_TARGETS[lv], el.setting_code(c, lv), LIGHT_MODE])
    print(f'[Perturbation] Day {DAY}, {LIGHT_MODE} mode, steps: {pert_steps}')


class LightNotApplied(Exception):
    pass


def _researcher_banner(lines):
    print('\n' + '=' * 70)
    for ln in lines:
        print('  ' + ln)
    print('=' * 70, flush=True)


def apply_light(cct_k, level, label, marker=None):
    """Put the luminaire into (cct_k, level) and log it.
    MANUAL: prompts the researcher (Coder output window), waits for F12, then
    checks the CCT the luminaire reports. AUTO: sends the command over the
    stick and raises LightNotApplied if the luminaire does not confirm it.
    Returns a dict describing what happened."""
    m = el.MANUAL_TABLE[(cct_k, level)]
    info = {'Light mode': LIGHT_MODE, 'Level': level,
            'LIGHT ADMIN output (lm)': m['output_lm'],
            'Measured lux (table)': m['lux'],
            'Auto target lux': el.LUX_TARGETS[level],
            'Commanded dimming %': None, 'Reported CCT (K)': None,
            'Reported dimming %': None, 'Verification': '', 'Change time (s)': None}
    code = marker if marker is not None else el.setting_code(cct_k, level)
    t_req = core.getTime()

    if LIGHT_MODE == 'auto':
        since = time.time()
        dim, ok = lavigo.set_cct_lux(cct_k, el.LUX_TARGETS[level], note=label)
        info['Commanded dimming %'] = round(dim, 1)
        st = lavigo.wait_for_status(since, timeout=5.0)
        if st:
            info['Reported CCT (K)'], info['Reported dimming %'] = st['cct_k'], st['dim_pct']
        if (not st or st['cct_k'] is None or st['dim_pct'] is None
                or abs(st['cct_k'] - cct_k) > CCT_TOLERANCE_K
                or abs(st['dim_pct'] - dim) > DIM_TOLERANCE_PCT):
            send_marker(78)
            log_task_timestamp(f'LIGHT NOT APPLIED {cct_k} K / {level} — {label}', 'error')
            raise LightNotApplied(f'{cct_k} K / {level}: luminaire reported {st}')
        info['Verification'] = 'confirmed by luminaire'
    else:
        send_marker(77)
        _researcher_banner([f'RESEARCHER — {label}',
                            f'In LIGHT ADMIN set:  {el.manual_instruction(cct_k, level)}',
                            'Make sure VTL is OFF. Press SEND in the app.',
                            f'Then press {MANUAL_CONFIRM_KEY.upper()} on the keyboard.'])
        wait_msg = visual.TextStim(win, text='Please wait a moment.\n\n'
                                   'The next part will start shortly.',
                                   font=FONT, color='#888888', height=0.035)
        kb.clearEvents()
        while True:
            wait_msg.draw(); win.flip()
            keys = [k.name for k in kb.getKeys(keyList=[MANUAL_CONFIRM_KEY, 'escape'])]
            if 'escape' in keys:
                show_pause_menu()
            if MANUAL_CONFIRM_KEY not in keys:
                continue
            if lavigo is None:
                info['Verification'] = 'not checked (stick not open)'
                break
            st = lavigo.wait_for_status(time.time(), timeout=5.0)
            if st is None:
                info['Verification'] = 'no reply from luminaire — researcher confirmed'
                print('[Light] No status reply — continuing on researcher confirmation.')
                break
            info['Reported CCT (K)'], info['Reported dimming %'] = st['cct_k'], st['dim_pct']
            if st['cct_k'] is not None and abs(st['cct_k'] - cct_k) <= CCT_TOLERANCE_K:
                info['Verification'] = 'CCT confirmed by luminaire'
                break
            print(f'[Light] WARNING: luminaire reports {st["cct_k"]} K, expected {cct_k} K. '
                  f'Fix it and press {MANUAL_CONFIRM_KEY.upper()} again, or press '
                  f'{MANUAL_ACCEPT_KEY.upper()} to accept anyway.', flush=True)
            kb.clearEvents()
            accepted = False
            while True:
                wait_msg.draw(); win.flip()
                k2 = [k.name for k in kb.getKeys(keyList=[MANUAL_CONFIRM_KEY,
                                                          MANUAL_ACCEPT_KEY, 'escape'])]
                if 'escape' in k2:
                    show_pause_menu()
                if MANUAL_ACCEPT_KEY in k2:
                    info['Verification'] = f'MISMATCH accepted (reported {st["cct_k"]} K)'
                    accepted = True; break
                if MANUAL_CONFIRM_KEY in k2:
                    break                              # re-check
            if accepted:
                break
    info['Change time (s)'] = round(core.getTime() - t_req, 1)
    send_marker(code)
    log_task_timestamp(f'Light {cct_k} K / {level} ({LIGHT_MODE}, '
                       f'{info["Verification"]}) — {label}', 'set')
    print(f'[Light] {label}: {cct_k} K / {level} — {info["Verification"]}', flush=True)
    return info


def lighting_shutdown():
    """Auto mode returns the light to neutral; always release the stick."""
    global lavigo
    if PERT_MODE and LIGHT_MODE == 'manual':
        _researcher_banner(['RESEARCHER — block finished.',
                            f'Set neutral in LIGHT ADMIN: '
                            f'{el.manual_instruction(*el.NEUTRAL_SETTING)}'])
    if lavigo is None:
        return
    try:
        if PERT_MODE and LIGHT_MODE == 'auto':
            lavigo.set_cct_lux(el.NEUTRAL_SETTING[0],
                               el.LUX_TARGETS[el.NEUTRAL_SETTING[1]],
                               note='session end — neutral')
            send_marker(62)
            core.wait(1.0)
    finally:
        lavigo.close()
        lavigo = None

# =============================================================================
# WEBCAM RECORDING — continuous session video capture (runs in background thread)
# =============================================================================
webcam_state   = {'recording': False, 'frames_written': 0, 'started_uk': None, 'stopped_uk': None}
_webcam_thread = None
_webcam_cap    = None
_webcam_writer = None
_webcam_lock   = threading.Lock()

def _webcam_loop():
    global _webcam_cap, _webcam_writer
    while webcam_state['recording']:
        ret, frame = _webcam_cap.read()
        if ret:
            with _webcam_lock:
                if _webcam_writer is not None:
                    _webcam_writer.write(frame)
                    webcam_state['frames_written'] += 1
        else:
            core.wait(0.005)

def list_available_cameras(max_index=6):
    """
    Utility — run this once to find which index corresponds to the JLC 1080P USB
    webcam vs the laptop's built-in camera, e.g.:
        python -c "from lighting_study_full import list_available_cameras; list_available_cameras()"
    Update WEBCAM_INDEX above to match whichever index reports ~1920x1080.
    """
    if not CV2_AVAILABLE:
        print('[Webcam] cv2 not available.'); return
    for i in range(max_index):
        cap = cv2.VideoCapture(i)
        if cap.isOpened():
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            print(f'Index {i}: available  (default {w}x{h})')
        else:
            print(f'Index {i}: not available')
        cap.release()

def webcam_start():
    """Starts continuous webcam recording (JLC 1080P USB camera) in a background thread.
    Tries WEBCAM_INDEX first, then WEBCAM_FALLBACK_INDICES. Safe no-op if unavailable."""
    global _webcam_cap, _webcam_writer, _webcam_thread
    if not (WEBCAM_ENABLED and CV2_AVAILABLE):
        print('[Webcam] Recording disabled or cv2 unavailable — skipping.')
        return
    if webcam_state['recording']:
        return  # already running

    candidate_indices = [WEBCAM_INDEX] + [i for i in WEBCAM_FALLBACK_INDICES if i != WEBCAM_INDEX]
    opened_index = None
    for idx in candidate_indices:
        cap = cv2.VideoCapture(idx)
        if cap.isOpened():
            _webcam_cap = cap
            opened_index = idx
            break
        cap.release()

    if opened_index is None:
        print('[WARNING] No webcam could be opened on any candidate index '
              f'{candidate_indices} — continuing without webcam recording. '
              'Run list_available_cameras() to check connected devices.')
        _webcam_cap = None
        return

    if opened_index != WEBCAM_INDEX:
        print(f'[WARNING] Configured WEBCAM_INDEX={WEBCAM_INDEX} (JLC 1080P) was not available — '
              f'recording from camera index {opened_index} instead. Verify this is the correct '
              f'camera, or run list_available_cameras() and update WEBCAM_INDEX.')

    # Request MJPG capture + 1080p — required by most USB webcams (incl. JLC 1080P)
    # to actually deliver 1920x1080 at 30fps rather than falling back to a lower default.
    _webcam_cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*WEBCAM_CAPTURE_FOURCC))
    _webcam_cap.set(cv2.CAP_PROP_FRAME_WIDTH,  WEBCAM_FRAME_WIDTH)
    _webcam_cap.set(cv2.CAP_PROP_FRAME_HEIGHT, WEBCAM_FRAME_HEIGHT)
    _webcam_cap.set(cv2.CAP_PROP_FPS,          WEBCAM_FPS)

    w = int(_webcam_cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or WEBCAM_FRAME_WIDTH
    h = int(_webcam_cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or WEBCAM_FRAME_HEIGHT
    if (w, h) != (WEBCAM_FRAME_WIDTH, WEBCAM_FRAME_HEIGHT):
        print(f'[Webcam] Camera reports {w}x{h} (requested {WEBCAM_FRAME_WIDTH}x{WEBCAM_FRAME_HEIGHT}) '
              '— recording at whatever resolution the camera actually granted.')

    fourcc = cv2.VideoWriter_fourcc(*WEBCAM_FOURCC)
    fp = filename_stem + '_WEBCAM.mp4'
    _webcam_writer = cv2.VideoWriter(fp, fourcc, WEBCAM_FPS, (w, h))

    webcam_state['recording']   = True
    webcam_state['started_uk']  = uk_now_str()
    _webcam_thread = threading.Thread(target=_webcam_loop, daemon=True)
    _webcam_thread.start()
    print(f'[Webcam] Recording started ({uk_now_str()} UK) on index {opened_index} → {fp}  '
          f'[{w}x{h} @ {WEBCAM_FPS}fps]')

def webcam_stop():
    """Stops the webcam recording thread, releases resources, and finalises the .mp4 file."""
    global _webcam_cap, _webcam_writer, _webcam_thread
    if not webcam_state['recording']:
        return
    webcam_state['recording']  = False
    webcam_state['stopped_uk'] = uk_now_str()
    if _webcam_thread is not None:
        _webcam_thread.join(timeout=2.0)
    with _webcam_lock:
        if _webcam_writer is not None:
            _webcam_writer.release()
            _webcam_writer = None
    if _webcam_cap is not None:
        _webcam_cap.release()
        _webcam_cap = None
    print(f'[Webcam] Recording stopped ({webcam_state["stopped_uk"]} UK) — '
          f'{webcam_state["frames_written"]} frames saved → {filename_stem}_WEBCAM.mp4')

# =============================================================================
# CALIBRATION
# =============================================================================
CAL_POINTS = [(0.5,0.5),(0.1,0.1),(0.9,0.1),(0.1,0.9),(0.9,0.9)]

def run_calibration(win):
    if TOBII_DUMMY_MODE or not eyetracker:
        t=visual.TextStim(win,text='[DUMMY] Calibration skipped.\n\nPress SPACE.',
                          color=TEXT_COLOR,height=0.05)
        t.draw(); win.flip(); event.waitKeys(keyList=['space']); return
    cal = tr.ScreenBasedCalibration(eyetracker)
    while True:
        cal.enter_calibration_mode()
        visual.TextStim(win,text='EYE TRACKER CALIBRATION\n\nFollow the dot.\nKeep head still.\n\nPress SPACE.',
                        color=TEXT_COLOR,height=0.045,wrapWidth=1.4).draw()
        win.flip(); event.waitKeys(keyList=['space'])
        od=visual.Circle(win,radius=0.03,fillColor='white',lineColor='white',units='height')
        id_=visual.Circle(win,radius=0.008,fillColor='black',lineColor='black',units='height')
        ww,wh=win.size
        for nx,ny in CAL_POINTS:
            px=(nx-0.5)*(ww/wh); py=(0.5-ny)
            for fr in range(60):
                od.radius=max(0.03*(1-fr/80),0.005); od.pos=(px,py); id_.pos=(px,py)
                od.draw(); id_.draw(); win.flip()
            cal.collect_data(nx,ny); core.wait(0.1)
        res=cal.compute_and_apply(); cal.leave_calibration_mode()
        ok=(res.status==tr.CALIBRATION_STATUS_SUCCESS)
        visual.TextStim(win,
            text=f'Calibration {"SUCCESS" if ok else "FAILED"}\n\nSPACE = continue\nR = redo',
            color='lime' if ok else 'red',height=0.05).draw()
        win.flip()
        if 'space' in event.waitKeys(keyList=['space','r']): break

# =============================================================================
# WINDOW + SHARED STIMS
# =============================================================================
from psychopy import monitors as psymon
mon=psymon.Monitor('study_mon'); mon.setWidth(MONITOR_WIDTH_CM); mon.setDistance(MONITOR_DIST_CM)
win=visual.Window(fullscr=FULLSCREEN,screen=SCREEN_NUMBER,color=BACKGROUND_COLOR,
                  colorSpace='hex',units='height',monitor=mon)
win.mouseVisible=False
kb=keyboard.Keyboard()
stim_text  = visual.TextStim(win,text='',font=FONT,color=TEXT_COLOR,height=0.08,wrapWidth=1.4)
instr_text = visual.TextStim(win,text='',font=FONT,color=TEXT_COLOR,height=0.04,
                              wrapWidth=1.4,alignText='center')
fix_cross  = visual.TextStim(win,text='+',font=FONT,color=TEXT_COLOR,height=0.06)

# =============================================================================
# PAUSE MENU + TASK NAVIGATION  (NEW)
# =============================================================================
# Ordered list of (display name, task function) built once exp_info is known —
# see build_task_funcs() near the bottom of the file. Declared here so the
# task-menu screen can reference the names before the functions are defined.
TASK_NAMES = ['PVT (Attention)', 'N-back (Memory)', 'Stroop (Go/No-Go)',
              'Reading']

class _JumpToTask(Exception):
    """Raised from deep inside a running task when the researcher/participant
    picks a task from the Task Menu (either from the pause screen or the
    end-of-task screen). Caught once, in the main pipeline loop in __main__,
    which then starts the chosen task. Any partial trial data already
    collected for the abandoned task stays in `results` and is still written
    out at the end."""
    def __init__(self, task_index):
        self.task_index = task_index
        super().__init__(f'Jump to task index {task_index}')

def show_task_menu():
    """Full-screen task picker. UP/DOWN to move, SPACE to select, G to go
    back to whichever menu opened this one (Pause Menu or end-of-task
    screen) without picking a task. Returns the chosen task index (0-based),
    or None if the user pressed G to go back."""
    idx = 0
    while True:
        lines = 'TASK MENU\n\nSelect a task to jump to:\n\n'
        for i, name in enumerate(TASK_NAMES):
            marker = '>> ' if i == idx else '     '
            lines += f'{marker}{i + 1}. {name}\n'
        lines += '\n\n▲ / ▼  to move       SPACE  to select       G = Go back'
        instr_text.text = lines
        instr_text.draw(); win.flip()
        keys = event.waitKeys(keyList=['up', 'down', 'space', 'g'])
        if 'up' in keys:
            idx = (idx - 1) % len(TASK_NAMES)
        elif 'down' in keys:
            idx = (idx + 1) % len(TASK_NAMES)
        elif 'space' in keys:
            return idx
        elif 'g' in keys:
            return None

def _confirm_quit():
    """Shows a Yes/No quit confirmation. If confirmed, saves everything and
    exits the programme (does not return). If declined, returns False."""
    global pause_event, rest_event
    instr_text.text = 'Quit study?\n\nSPACE = Yes, quit\nESC = No, go back'
    instr_text.draw(); win.flip()
    k = event.waitKeys(keyList=['space', 'escape'])
    if 'space' in k:
        send_marker(99)
        if pause_event is not None:
            log_task_timestamp(pause_event, 'end')
            pause_event = None
        end_task_timestamp('aborted')
        if rest_event is not None:
            log_task_timestamp(rest_event, 'end')
            rest_event = None
        log_task_timestamp('Session shutdown — save outputs and stop recordings', 'start')
        save_summary_excel(); tobii_stop(); webcam_stop(); lighting_shutdown()
        log_task_timestamp('Session shutdown — save outputs and stop recordings', 'end')
        log_task_timestamp('PsychoPy session', 'aborted')
        save_task_timestamps()
        task_timestamps_file.close()
        win.close(); core.quit()
    return False

def show_pause_menu():
    """Opened whenever ESC is pressed during a task. Freezes the task and
    offers Continue / Task Menu / Quit. Returns the number of seconds spent
    paused (so callers can compensate a duration-tracking Clock via
    clock.add(paused)) when the participant chooses to continue. Raises
    _JumpToTask if Task Menu is chosen. Exits the programme entirely
    (does not return) if Quit is confirmed."""
    global pause_event
    prev_task = gaze_state['task']
    gaze_state['task'] = 'PAUSED'
    send_marker(90)
    pause_start = core.getTime()
    pause_event = f'{active_task_event or rest_event or prev_task} — pause'
    log_task_timestamp(pause_event, 'start')

    while True:
        if PERT_MODE:   # no task menu in the perturbation block
            instr_text.text = 'PAUSED\n\nSPACE = Continue\nQ = Quit study'
            pause_keys = ['space', 'q']
        else:
            instr_text.text = 'PAUSED\n\nSPACE = Continue\nT = Task Menu\nQ = Quit study'
            pause_keys = ['space', 't', 'q']
        instr_text.draw(); win.flip()
        keys = event.waitKeys(keyList=pause_keys)

        if 'space' in keys:
            gaze_state['task'] = prev_task
            send_marker(91)
            log_task_timestamp(pause_event, 'end')
            pause_event = None
            return core.getTime() - pause_start

        elif 't' in keys:
            next_idx = show_task_menu()
            if next_idx is None:
                continue   # user pressed G — back to the pause menu itself
            gaze_state['task'] = 'IDLE'
            send_marker(91)
            log_task_timestamp(pause_event, 'end')
            pause_event = None
            raise _JumpToTask(next_idx)

        elif 'q' in keys:
            _confirm_quit()   # only returns (False) if the user backed out
            # loop back round to the pause menu; pause_start is left as-is,
            # so time spent in the quit-confirmation screen still counts as
            # paused time once the participant does continue/jump/quit.

def show_end_of_task_screen(task_name):
    """Shown automatically after every task finishes normally. Lets the
    researcher/participant continue to the next task, jump to a different
    one, drop into the Pause Menu, or quit. Returns ('next', None) or
    ('menu', task_index)."""
    while True:
        instr_text.text = (f'{task_name} complete.\n\n'
                            'SPACE = Continue to next task\n'
                            'T = Task Menu (jump to a different task)\n'
                            'P = Pause Menu\n'
                            'Q = Quit study')
        instr_text.draw(); win.flip()
        keys = event.waitKeys(keyList=['space', 't', 'p', 'q'])

        if 'space' in keys:
            return ('next', None)
        elif 't' in keys:
            jump_idx = show_task_menu()
            if jump_idx is None:
                continue   # user pressed G — back to this end-of-task screen
            return ('menu', jump_idx)
        elif 'p' in keys:
            # Opens the same Pause Menu used mid-task. "Continue" from there
            # just means "go back to this end-of-task screen" — there's no
            # active task to resume. "Task Menu" from within it raises
            # _JumpToTask, which propagates straight out of this function
            # and is caught by the main pipeline loop.
            show_pause_menu()
        elif 'q' in keys:
            _confirm_quit()   # only returns if the user backed out — loop again

def _check_esc(clock=None):
    """Non-blocking check for an ESC key press.
    - If ESC was NOT pressed: returns 0 immediately.
    - If ESC WAS pressed: opens the pause menu (show_pause_menu). If the
      participant chooses to continue, returns the number of seconds spent
      paused; pass the task's duration-tracking Clock via `clock=` and this
      is automatically compensated with clock.add(paused), so the pause
      doesn't eat into the task's time budget. If Task Menu is chosen this
      raises _JumpToTask (unwinds out of the currently running task — caught
      in the main pipeline loop). If Quit is confirmed, the session is saved
      and the programme exits (this call does not return)."""
    if event.getKeys(keyList=['escape']):
        paused = show_pause_menu()
        if clock is not None:
            clock.add(paused)
        return paused
    return 0

def show_instr(text):
    instr_text.text=text; instr_text.draw(); win.flip()
    event.waitKeys(keyList=['space','escape']); _check_esc()

def show_fix(dur=0.5):
    fix_cross.draw(); win.flip(); core.wait(dur); _check_esc()

def countdown(n=3):
    for i in range(n,0,-1):
        stim_text.text=str(i); stim_text.height=0.12; stim_text.draw(); win.flip(); core.wait(1.0)
    stim_text.height=0.08

# =============================================================================
# COLLECTED RESULTS STORE
# =============================================================================
results = {
    'pvt_trials':[], 'nback_trials':[], 'stroop_trials':[],
    'reading_trials':[],
    'arith_trials':[], 'pert_ratings':[], 'pert_steps':[],
}

# =============================================================================
# TASK 1 — PVT
# =============================================================================
def run_pvt(practice=False):
    gaze_state['task'] = 'PVT_PRACTICE' if practice else 'PVT'
    duration = PRACTICE_PVT_DURATION if practice else PVT_DURATION
    label = 'PRACTICE — ' if practice else ''
    store = [] if practice else results['pvt_trials']

    show_instr(
        f'{label}ATTENTION TASK\n\n'
        'Wait for a number counter to appear on screen.\n'
        'Press SPACE as quickly as possible when it appears.\n\n'
        'Do NOT press SPACE before you see the counter.\n\n'
        'Press SPACE to begin.'
    )
    countdown()
    if not practice: send_marker(20)
    start_task_timestamp('PVT', practice)
    tc=core.Clock(); tn=0

    while tc.getTime()<duration:
        _check_esc(clock=tc)
        fp=random.uniform(PVT_MIN_ISI,PVT_MAX_ISI)
        fp_c=core.Clock(); early=False
        win.flip()

        onset_time = global_clock.getTime()
        while fp_c.getTime()<fp:
            for k in kb.getKeys(keyList=['space','escape']):
                if k.name=='escape': _check_esc(clock=tc)
                if k.name=='space':
                    early=True
                    store.append({
                        'UK Time':uk_now_str(),
                        'Trial Number':tn,'Foreperiod':round(fp,3),
                        'Reaction Time (RT)':None,'Number of False Starts':1,'Number of Lapses':0,
                        'Stimulus Onset Time':round(onset_time,3),'Response Time':round(global_clock.getTime(),3),
                        'task_time':round(tc.getTime(),3),**get_gaze_snap()})
                    break
            if early: break

        if early:
            stim_text.text='Too early!'; stim_text.color='red'
            stim_text.draw(); win.flip(); core.wait(0.8); stim_text.color=TEXT_COLOR
            tn+=1; continue

        if not practice: send_marker(101)
        onset_time = global_clock.getTime()
        sc=core.Clock(); responded=False; rt=None
        g0=get_gaze_snap()

        while not responded:
            stim_text.text=str(int(sc.getTime()*1000))
            stim_text.draw(); win.flip()
            for k in kb.getKeys(keyList=['space','escape']):
                if k.name=='escape': _check_esc(clock=tc)
                if k.name=='space': rt=sc.getTime()*1000; responded=True
            if sc.getTime()>3.0 or tc.getTime()>=duration: break

        resp_time = global_clock.getTime() if responded else None
        stim_text.text=f'{int(rt)} ms' if rt else 'Miss!'
        stim_text.color='yellow' if (rt and rt>500) else ('red' if not rt else 'white')
        stim_text.draw(); win.flip(); core.wait(0.5); stim_text.color=TEXT_COLOR

        store.append({
            'UK Time':uk_now_str(),
            'Trial Number':tn,'Foreperiod':round(fp,3),
            'Reaction Time (RT)':round(rt,1) if rt else None,
            'Number of False Starts':0,'Number of Lapses':1 if (rt and rt>500) else 0,
            'Stimulus Onset Time':round(onset_time,3),'Response Time':round(resp_time,3) if resp_time else None,
            'task_time':round(tc.getTime(),3),**g0})
        tn+=1

    if not practice: send_marker(21)
    end_task_timestamp()
    gaze_state['task']='IDLE'
    if practice:
        instr_text.text='Practice complete.\n\nPress SPACE to begin the real task.'
        instr_text.draw(); win.flip()
        event.waitKeys(keyList=['space','escape']); _check_esc()
    else:
        instr_text.text='Task complete.\n\nPlease wait...'; instr_text.draw(); win.flip(); core.wait(3.0)

# =============================================================================
# TASK 2 — N-BACK
# =============================================================================
def _gen_nback(n=200,nb=2,tr_=0.3,lr=0.1):
    seq=[]
    for i in range(n):
        if i<nb: seq.append({'letter':random.choice(NBACK_LETTERS),'is_target':False,'is_lure':False}); continue
        r=random.random()
        if r<tr_:   seq.append({'letter':seq[i-nb]['letter'],'is_target':True,'is_lure':False})
        elif r<tr_+lr:
            lp=i-nb+random.choice([-1,1])
            ll=seq[lp]['letter'] if 0<=lp<len(seq) else random.choice(NBACK_LETTERS)
            seq.append({'letter':ll,'is_target':False,'is_lure':True})
        else:
            rec=[seq[i-j]['letter'] for j in range(1,nb+2) if i-j>=0]
            opts=[l for l in NBACK_LETTERS if l not in rec] or NBACK_LETTERS
            seq.append({'letter':random.choice(opts),'is_target':False,'is_lure':False})
    return seq

def run_nback(version='V1', practice=False):
    gaze_state['task'] = 'NBACK_PRACTICE' if practice else 'NBACK'
    label = 'PRACTICE — ' if practice else ''
    store = [] if practice else results['nback_trials']

    show_instr(
        f'{label}MEMORY TASK  ({NBACK_LEVEL}-back)\n\n'
        'Letters will appear one at a time.\n\n'
        f'Press SPACE if the current letter is the SAME\n'
        f'as the one shown {NBACK_LEVEL} letters ago.\n\n'
        'Do NOT press SPACE for any other letter.\n\n'
        'Press SPACE to begin.'
    )
    if practice:
        random.seed(7)
        seq=_gen_nback(n=PRACTICE_NBACK_TRIALS); random.seed()
        duration = 10**6   # trial count is the real limiter during practice
    else:
        random.seed(42 if version=='V1' else 99)
        seq=_gen_nback(); random.seed()
        duration = NBACK_DURATION
    countdown()
    if not practice: send_marker(30)
    start_task_timestamp('N-back', practice)
    tc=core.Clock(); i=0

    while tc.getTime()<duration and i<len(seq):
        _check_esc(clock=tc)
        t=seq[i]
        mk=201 if t['is_target'] else (202 if t['is_lure'] else 203)

        stim_text.text=t['letter']; stim_text.height=0.14
        stim_text.draw(); win.flip()
        if not practice: send_marker(mk)
        g0=get_gaze_snap()

        sc=core.Clock(); resp=None; rt=None
        while sc.getTime()<NBACK_STIM_DUR:
            for k in kb.getKeys(keyList=['space','escape']):
                if k.name=='escape': _check_esc(clock=tc)
                if k.name=='space' and resp is None:
                    resp='hit' if t['is_target'] else 'false_alarm'; rt=k.rt*1000

        win.flip()
        ic=core.Clock()
        while ic.getTime()<NBACK_ISI:
            for k in kb.getKeys(keyList=['space','escape']):
                if k.name=='escape': _check_esc(clock=tc)
                if k.name=='space' and resp is None:
                    resp='hit' if t['is_target'] else 'false_alarm'
                    rt=(NBACK_STIM_DUR+k.rt)*1000

        if resp is None: resp='miss' if t['is_target'] else 'correct_rejection'

        store.append({
            'UK Time':uk_now_str(),
            'Trial Number':i,'Stimulus Presented':t['letter'],
            'Target vs Non-target Trial':'Target' if t['is_target'] else 'Non-Target',
            'Correct Response':'SPACE' if t['is_target'] else 'None',
            'Participant Response':'SPACE' if resp in ('hit','false_alarm') else 'None',
            'ResultType':resp, 'Reaction Time (Correct Targets)':round(rt,1) if (rt and resp=='hit') else None,
            'task_time':round(tc.getTime(),3),**g0})
        # Intern fix 3:
        # Stream the reaction time using the same correction dataset.py applies in training
        _row = store[-1]
        if (not practice and lsl_outlet_nback is not None
                and _row['Reaction Time (Correct Targets)'] is not None):
            try:
                lsl_outlet_nback.push_sample([_row['Reaction Time (Correct Targets)'] - _row['task_time'] * 1000])
            except Exception:
                pass
        i+=1; stim_text.height=0.08

    if not practice: send_marker(31)
    end_task_timestamp()
    gaze_state['task']='IDLE'
    if practice:
        instr_text.text='Practice complete.\n\nPress SPACE to begin the real task.'
        instr_text.draw(); win.flip()
        event.waitKeys(keyList=['space','escape']); _check_esc()
    else:
        instr_text.text='Task complete.\n\nPlease wait...'; instr_text.draw(); win.flip(); core.wait(3.0)

# =============================================================================
# TASK 3 — STROOP GO / NO-GO
# =============================================================================
STROOP_COLORS = {'RED': '#FF4444', 'BLUE': '#4488FF', 'GREEN': '#44BB44', 'YELLOW': '#FFD700'}

def _gen_stroop_gng(version='V1'):
    names=list(STROOP_COLORS.keys()); go=STROOP_GO_COLOR; nogo_cs=[c for c in names if c!=go]; trials=[]
    random.seed(42 if version=='V1' else 99)
    for _ in range(25): trials.append({'word':go,'ink':go,'go_nogo':'GO','condition':'congruent'})
    for _ in range(25): trials.append({'word':random.choice(nogo_cs),'ink':go,'go_nogo':'GO','condition':'incongruent'})
    for _ in range(37):
        c=random.choice(nogo_cs)
        trials.append({'word':c,'ink':c,'go_nogo':'NOGO','condition':'congruent'})
    for _ in range(38): trials.append({'word':go,'ink':random.choice(nogo_cs),'go_nogo':'NOGO','condition':'incongruent'})
    random.shuffle(trials); random.seed(); return trials

def run_stroop(version='V1', practice=False):
    gaze_state['task'] = 'STROOP_PRACTICE' if practice else 'STROOP'
    go_col=STROOP_GO_COLOR; go_hex=STROOP_COLORS[go_col]
    label = 'PRACTICE — ' if practice else ''
    store = [] if practice else results['stroop_trials']

    show_instr(f'{label}COLOUR TASK  (Go / No-Go)\n\nA colour word will appear.\nFocus on the INK COLOUR.\n\nPress SPACE  →  if ink is  {go_col}\nDo NOT press  →  if ink is any other colour\n\nPress SPACE to begin.')

    if practice:
        trials=_gen_stroop_gng(version)[:PRACTICE_STROOP_TRIALS]
        duration = 10**6   # trial count is the real limiter during practice
    else:
        trials=_gen_stroop_gng(version)
        duration = STROOP_DURATION
    countdown()
    if not practice: send_marker(40)
    start_task_timestamp('Stroop Go/No-Go', practice)
    tc=core.Clock(); i=0

    while tc.getTime()<duration and i<len(trials):
        _check_esc(clock=tc); t=trials[i]; show_fix(0.35)
        mk = 301 if (t['go_nogo']=='GO' and t['condition']=='congruent') else 302 if t['go_nogo']=='GO' else 303 if t['condition']=='congruent' else 304

        stim_text.text=t['word']; stim_text.color=STROOP_COLORS[t['ink']]; stim_text.height=0.10
        stim_text.draw(); win.flip()
        if not practice: send_marker(mk)
        g0=get_gaze_snap()

        sc=core.Clock(); pressed=False; rt=None
        while sc.getTime()<STROOP_STIM_DUR:
            for k in kb.getKeys(keyList=['space','escape']):
                if k.name=='escape': _check_esc(clock=tc)
                if k.name=='space' and not pressed: pressed=True; rt=k.rt*1000

        stim_text.color=TEXT_COLOR; win.flip(); core.wait(STROOP_ISI)
        is_go=(t['go_nogo']=='GO')
        if is_go and pressed: resp_type='hit'; corr=True
        elif is_go and not pressed: resp_type='miss'; corr=False
        elif not is_go and not pressed: resp_type='correct_rejection'; corr=True
        else: resp_type='commission_error'; corr=False

        store.append({
            'UK Time':uk_now_str(),
            'Trial Number':i,'Stimulus Colour':t['ink'],'Trial Type (GO/NO-GO)':t['go_nogo'],
            'ConditionType':t['condition'],'WordText':t['word'],
            'Participant Response':'SPACE' if pressed else 'None',
            'ResultType':resp_type,'Correct':corr,
            'Reaction Time (GO trials)':round(rt,1) if (rt and is_go) else None,
            'task_time':round(tc.getTime(),3),**g0
        })
        i+=1; stim_text.height=0.08

    if not practice: send_marker(41)
    end_task_timestamp()
    gaze_state['task']='IDLE'
    if practice:
        instr_text.text='Practice complete.\n\nPress SPACE to begin the real task.'
        instr_text.draw(); win.flip()
        event.waitKeys(keyList=['space','escape']); _check_esc()
    else:
        instr_text.text='Task complete.\n\nPlease wait...'; instr_text.draw(); win.flip(); core.wait(3.0)

# =============================================================================
# TASK 4 — READING  (full passage set — both task versions, 2 passages each)
# =============================================================================
PASSAGES = {
'V1':[
  {'title':'Passage 1',
   'text':(
     "Urban green spaces play a critical role in the mental health of city dwellers. "
     "Research consistently shows that access to parks and gardens reduces stress hormones "
     "such as cortisol, lowers blood pressure, and improves mood. Even brief exposures of "
     "20 to 30 minutes in a natural setting can produce measurable psychological benefits. "
     "Cities that invest in green infrastructure therefore provide not only aesthetic value "
     "but meaningful public health outcomes. However, access to green space is not equally "
     "distributed. Lower-income neighbourhoods often have fewer parks and those that exist "
     "are frequently smaller and less well maintained."
   ),
   'questions':[
     {'q':'What is reduced by green space exposure?',
      'opts':['A) Heart rate','B) Cortisol','C) Dopamine','D) Blood glucose'],'ans':'B'},
     {'q':'How long does exposure need to produce measurable benefits?',
      'opts':['A) 5–10 min','B) 10–15 min','C) 20–30 min','D) Over 1 hour'],'ans':'C'},
     {'q':'Who benefits LEAST from urban green spaces?',
      'opts':['A) Elderly','B) Children','C) Lower-income residents','D) Chronically ill'],'ans':'C'},
     {'q':'Besides reducing cortisol, what else does green space access do, according to the passage?',
      'opts':['A) Raises blood pressure','B) Lowers blood pressure','C) Increases heart rate','D) Has no other effect'],'ans':'B'},
     {'q':'How are parks in lower-income neighbourhoods described?',
      'opts':['A) Larger and better maintained','B) Equally distributed','C) Fewer, smaller and less well maintained','D) Not mentioned in the passage'],'ans':'C'},
   ]},
  {'title':'Passage 2',
   'text':(
     "The circadian rhythm is an internal biological clock regulating sleep, hormone secretion, "
     "body temperature, and metabolism over a 24-hour cycle. It is synchronised primarily by light "
     "exposure, particularly blue wavelengths. Intrinsically photosensitive retinal ganglion cells "
     "(ipRGCs) are most sensitive to light around 480 nanometres and project to the suprachiasmatic "
     "nucleus — the brain's master clock. Circadian disruption is linked to metabolic disorders, "
     "cardiovascular disease, and depression."
   ),
   'questions':[
     {'q':'What wavelength are ipRGCs most sensitive to?',
      'opts':['A) 380 nm','B) 430 nm','C) 480 nm','D) 550 nm'],'ans':'C'},
     {'q':'Where is the master clock?',
      'opts':['A) Hippocampus','B) Suprachiasmatic nucleus','C) Amygdala','D) Prefrontal cortex'],'ans':'B'},
     {'q':'Which is NOT listed as a consequence of circadian disruption?',
      'opts':['A) Metabolic disorders','B) CVD','C) Depression','D) Immune reduction'],'ans':'D'},
     {'q':'What does the circadian rhythm regulate, according to the passage?',
      'opts':['A) Only sleep','B) Sleep, hormone secretion, body temperature and metabolism','C) Only body temperature','D) Digestion only'],'ans':'B'},
     {'q':'Over what period does the circadian rhythm cycle?',
      'opts':['A) 12 hours','B) 24 hours','C) 48 hours','D) 7 days'],'ans':'B'},
   ]},
],
'V2':[
  {'title':'Passage 1',
   'text':(
     "Sleep cycles through stages approximately every 90 minutes: light sleep, slow-wave deep sleep, "
     "and REM sleep — each with distinct EEG signatures. Slow-wave sleep supports physical restoration "
     "and memory consolidation; REM sleep is linked to emotional processing. Disruption impairs "
     "attention, working memory, and decision-making. Adults require seven to nine hours for optimal "
     "cognitive performance."
   ),
   'questions':[
     {'q':'How long is one sleep cycle?',
      'opts':['A) 45 min','B) 60 min','C) 90 min','D) 120 min'],'ans':'C'},
     {'q':'Which stage supports emotional processing?',
      'opts':['A) Light sleep','B) Slow-wave','C) REM','D) Stage 1'],'ans':'C'},
     {'q':'How many hours do adults need?',
      'opts':['A) 5–6','B) 6–7','C) 7–9','D) >9'],'ans':'C'},
     {'q':'What does slow-wave sleep support, according to the passage?',
      'opts':['A) Emotional processing','B) Physical restoration and memory consolidation','C) Digestion','D) Attention only'],'ans':'B'},
     {'q':'What can sleep disruption impair, according to the passage?',
      'opts':['A) Attention, working memory and decision-making','B) Only physical growth','C) Vision','D) Hearing'],'ans':'A'},
   ]},
  {'title':'Passage 2',
   'text':(
     "Thermal comfort depends on air temperature, radiant temperature, humidity, air velocity, "
     "clothing, and metabolic rate. ISO 7730 uses the Predicted Mean Vote (PMV) index on a "
     "seven-point scale. Because individual preferences vary, a single set-point rarely satisfies "
     "everyone. Personal comfort models — trained on skin temperature, HRV, and galvanic skin "
     "response — can predict individual preference in real time."
   ),
   'questions':[
     {'q':'What does PMV stand for?',
      'opts':['A) Personal Mean Variance','B) Predicted Mean Vote',
              'C) Physical Metabolic Value','D) Perceived Mean Variance'],'ans':'B'},
     {'q':'Which standard uses PMV?',
      'opts':['A) ISO 9001','B) ISO 14001','C) ISO 7730','D) ISO 45001'],'ans':'C'},
     {'q':'Which signal is NOT mentioned for comfort models?',
      'opts':['A) Skin temp','B) HRV','C) GSR','D) Blood pressure'],'ans':'D'},
     {'q':'What scale does the PMV index use?',
      'opts':['A) Five-point','B) Seven-point','C) Ten-point','D) Three-point'],'ans':'B'},
     {'q':'What does thermal comfort depend on, according to the passage?',
      'opts':['A) Only air temperature','B) Air temperature, radiant temperature, humidity, air velocity, clothing and metabolic rate','C) Only clothing','D) Only humidity'],'ans':'B'},
   ]},
],
}

PRACTICE_PASSAGE = {
  'title':'Practice Passage',
  'text':(
    "This is a short practice passage so you can try out the reading task "
    "before the real one begins. Read it carefully, then press SPACE to "
    "answer one practice question about it. Your answer here is not "
    "recorded — it is just so you know what to expect."
  ),
  'questions':[
    {'q':'What should you do after reading this passage?',
     'opts':['A) Close your eyes','B) Press SPACE to answer a practice question',
             'C) Wait for the researcher','D) Nothing'],'ans':'B'},
  ]}

def run_reading(version='V1', practice=False):
    gaze_state['task'] = 'READING_PRACTICE' if practice else 'READING'
    label = 'PRACTICE — ' if practice else ''
    store = [] if practice else results['reading_trials']
    passages = [PRACTICE_PASSAGE] if practice else PASSAGES.get(version,PASSAGES['V1'])

    show_instr(f'{label}READING TASK\n\nRead each passage carefully.\n\nPress SPACE when finished reading to start the questions.\n\nPress SPACE to begin.')
    if not practice: send_marker(50)
    start_task_timestamp('Reading comprehension', practice)
    tc=core.Clock()

    for pi,passage in enumerate(passages):
        _check_esc()
        ps=visual.TextStim(win,text=passage['text'],font=FONT,color=TEXT_COLOR,height=0.034,wrapWidth=1.5,alignText='left')
        ts=visual.TextStim(win,text=passage['title'],font=FONT,color='lightgrey',height=0.04,pos=(0,0.42))

        g0=get_gaze_snap()
        read_start=tc.getTime()
        ps.draw(); ts.draw(); win.flip()
        event.waitKeys(keyList=['space'])
        read_dur=tc.getTime()-read_start

        for qi,q in enumerate(passage['questions']):
            q_start=tc.getTime()
            full_q_text=f"{q['q']}\n\n" + "\n".join(q['opts'])
            visual.TextStim(win,text=full_q_text,font=FONT,color=TEXT_COLOR,height=0.036,wrapWidth=1.4,alignText='left').draw()
            win.flip()

            resp=event.waitKeys(keyList=['a','b','c','d','escape'])
            q_dur=tc.getTime()-q_start
            if 'escape' in resp: _check_esc()

            ans_selected=resp[0].upper()
            is_corr=(ans_selected==q['ans'])

            store.append({
                'UK Time':uk_now_str(),
                'Reading Passage ID':f"P{pi+1}",'Question Number':qi+1,
                'Reading Completion Time':round(read_dur,2),
                'Question Response Time':round(q_dur,2),
                'Total Task Time':round(read_dur+q_dur,2),
                'Response Selected (A/B/C/D)':ans_selected,
                'Correct Answer':q['ans'],
                'IsCorrect':1 if is_corr else 0,
                **g0
            })

        if pi<len(passages)-1:
            instr_text.text='Next passage in 3 seconds...'; instr_text.draw(); win.flip(); core.wait(3.0)

    if not practice: send_marker(51)
    end_task_timestamp()
    gaze_state['task']='IDLE'
    if practice:
        instr_text.text='Practice complete.\n\nPress SPACE to begin the real task.'
        instr_text.draw(); win.flip()
        event.waitKeys(keyList=['space','escape']); _check_esc()
    else:
        instr_text.text='Task complete.\n\nPlease wait...'; instr_text.draw(); win.flip(); core.wait(3.0)

# =============================================================================
# PERTURBATION BLOCK — settle → mental arithmetic → ratings, per light step
# =============================================================================
DIGIT_KEYS = {str(d): str(d) for d in range(10)}
DIGIT_KEYS.update({f'num_{d}': str(d) for d in range(10)})
ENTER_KEYS = ['return', 'num_enter']

def _gen_problem(rng):
    """Two-digit addition or subtraction with a two-digit answer."""
    if rng.random() < 0.5:
        a = rng.randint(12, 79); b = rng.randint(12, 99 - a); op = '+'; ans = a + b
    else:
        a = rng.randint(31, 99); b = rng.randint(12, a - 10); op = '−'; ans = a - b
    return a, op, b, ans

def _wait_with_pause(duration, draw):
    """Show `draw()` for `duration` s; ESC pauses and the pause is added back."""
    clock = core.Clock()
    while clock.getTime() < duration:
        draw(); win.flip()
        if kb.getKeys(keyList=['escape']):
            clock.add(show_pause_menu())

def run_arithmetic(duration, step=0, setting=None, practice=False):
    """Self-paced mental arithmetic: type the answer, ENTER to submit,
    BACKSPACE to correct. Problems are generated from participant/day/step,
    so every step gets new but reproducible problems."""
    gaze_state['task'] = 'ARITH_PRACTICE' if practice else f'ARITH_STEP_{step}'
    rng = random.Random(f"{exp_info['Participant ID']}-{DAY}-{step}-{practice}")
    problem_stim = visual.TextStim(win, text='', font=FONT, color=TEXT_COLOR,
                                   height=0.10, pos=(0, 0.08))
    answer_stim = visual.TextStim(win, text='', font=FONT, color='#9ecbff',
                                  height=0.09, pos=(0, -0.10))
    hint_stim = visual.TextStim(win, text='type answer  ·  ENTER = submit  ·  BACKSPACE = correct',
                                font=FONT, color='#777777', height=0.025, pos=(0, -0.40))
    kb.clearEvents()
    if not practice:
        send_marker(73)
    start_task_timestamp(f'Mental arithmetic step {step}', practice)
    tc = core.Clock()
    n = 0
    while tc.getTime() < duration:
        a, op, b, ans = _gen_problem(rng)
        problem_stim.text = f'{a} {op} {b} ='
        typed = ''
        if not practice:
            send_marker(76)
        pc = core.Clock(); onset = global_clock.getTime(); submitted = False
        while tc.getTime() < duration and not submitted:
            answer_stim.text = typed or '_'
            problem_stim.draw(); answer_stim.draw(); hint_stim.draw(); win.flip()
            for k in kb.getKeys(keyList=list(DIGIT_KEYS) + ENTER_KEYS + ['backspace', 'escape'],
                                waitRelease=False):
                if k.name == 'escape':
                    paused = show_pause_menu(); tc.add(paused); pc.add(paused)
                elif k.name in DIGIT_KEYS and len(typed) < 3:
                    typed += DIGIT_KEYS[k.name]
                elif k.name == 'backspace':
                    typed = typed[:-1]
                elif k.name in ENTER_KEYS and typed:
                    submitted = True; break
        if not submitted:
            break                        # time ran out mid-problem — not scored
        correct = int(typed) == ans
        if not practice:
            results['arith_trials'].append({
                'UK Time': uk_now_str(), 'Day': DAY, 'Step': step,
                'CCT (K)': setting[0] if setting else None,
                'Level': setting[1] if setting else None,
                'Problem Number': n, 'Problem': f'{a} {op} {b}', 'Correct Answer': ans,
                'Response': int(typed), 'Correct': correct,
                'RT (ms)': round(pc.getTime() * 1000, 1),
                'Onset Time': round(onset, 3), 'task_time': round(tc.getTime(), 3),
                **get_gaze_snap()})
        n += 1
    if not practice:
        send_marker(74)
    end_task_timestamp()
    gaze_state['task'] = 'IDLE'

RATING_ITEMS = [
    ('Brightness', 'How is the BRIGHTNESS of the lighting?',
     '1 = much too dim     4 = just right     7 = much too bright', [str(i) for i in range(1, 8)]),
    ('Colour', 'How is the COLOUR of the lighting?',
     '1 = much too warm (yellow)     4 = just right     7 = much too cool (blue)', [str(i) for i in range(1, 8)]),
    ('Visual comfort', 'How VISUALLY COMFORTABLE is the lighting?',
     '1 = very uncomfortable     7 = very comfortable', [str(i) for i in range(1, 8)]),
    ('Acceptable for work', 'Would this lighting be ACCEPTABLE for working?',
     'Y = yes     N = no', ['y', 'n']),
    ('KSS', 'How SLEEPY do you feel right now?',
     '1 = extremely alert   3 = alert   5 = neither   7 = sleepy, no effort to stay awake\n'
     '9 = very sleepy, fighting sleep', [str(i) for i in range(1, 10)]),
]

def run_pert_ratings(step, setting):
    """One screen per item; number keys (top row or keypad) or Y/N."""
    send_marker(75)
    log_task_timestamp(f'Perturbation ratings step {step}', 'start')
    row = {'UK Time': uk_now_str(), 'Day': DAY, 'Step': step,
           'CCT (K)': setting[0], 'Level': setting[1]}
    for name, question, scale, valid in RATING_ITEMS:
        keys = valid + [f'num_{v}' for v in valid if v.isdigit()] + ['escape']
        rc = core.Clock()
        while True:
            instr_text.text = f'{question}\n\n{scale}'
            instr_text.draw(); win.flip()
            k = event.waitKeys(keyList=keys)[0]
            if k == 'escape':
                show_pause_menu(); continue
            break
        val = k.replace('num_', '')
        row[name] = val.upper() if not val.isdigit() else int(val)
        row[f'{name} RT (s)'] = round(rc.getTime(), 2)
    results['pert_ratings'].append(row)
    log_task_timestamp(f'Perturbation ratings step {step}', 'end')
    return row

def run_perturbation_block():
    block_start = core.getTime()
    send_marker(70)
    log_task_timestamp(f'Perturbation block — Day {DAY} ({LIGHT_MODE})', 'start')
    try:
        apply_light(*el.NEUTRAL_SETTING, 'neutral before step 1', marker=62)

        show_instr('LIGHTING STEPS\n\n'
                   f'The lighting will change {len(pert_steps)} times.\n\n'
                   'Each time: look at the cross for 30 seconds,\n'
                   'then solve sums for 3 minutes, then answer a few short questions.\n\n'
                   'SUMS: type the answer with the number keys and press ENTER.\n'
                   'Work as quickly and accurately as you can.\n\n'
                   'Press SPACE for a short practice.')
        run_arithmetic(PERT_PRACTICE_S, step=0, practice=True)

        remaining = PERT_NEUTRAL_S.get(DAY, 0) - (core.getTime() - block_start)
        if remaining > 0:          # Day 2: finish the neutral transition after VTL
            msg = visual.TextStim(win, text='Please relax and look at the screen.\n\n'
                                  'The next part will start automatically.',
                                  font=FONT, color='#888888', height=0.035)
            _wait_with_pause(remaining, msg.draw)
        else:
            show_instr('Practice complete.\n\nPress SPACE to start.')

        for step, (cct_k, level) in enumerate(pert_steps, 1):
            step_uk = uk_now_str()
            light = apply_light(cct_k, level, f'Day {DAY} step {step}')
            gaze_state['task'] = f'PERT_SETTLE_{step}'
            send_marker(72)
            _wait_with_pause(PERT_SETTLE_S, fix_cross.draw)
            n_before = len(results['arith_trials'])
            run_arithmetic(PERT_ARITH_S, step=step, setting=(cct_k, level))
            trials = results['arith_trials'][n_before:]
            ratings = run_pert_ratings(step, (cct_k, level))
            n_corr = sum(t['Correct'] for t in trials)
            corr_rts = [t['RT (ms)'] for t in trials if t['Correct']]
            results['pert_steps'].append({
                'Participant ID': exp_info['Participant ID'], 'Day': DAY, 'Step': step,
                'Step start (UK)': step_uk, 'CCT (K)': cct_k,
                'Marker': el.setting_code(cct_k, level), **light,
                'Problems attempted': len(trials), 'Problems correct': n_corr,
                'Accuracy (%)': round(100 * n_corr / len(trials), 1) if trials else None,
                'Correct per minute': round(n_corr / (PERT_ARITH_S / 60), 2),
                'Mean RT correct (ms)': round(statistics.mean(corr_rts), 1) if corr_rts else None,
                **{k: ratings[k] for k, *_ in RATING_ITEMS}})
            save_summary_excel()   # save after every step in case of a crash
    except LightNotApplied as err:
        print(f'[ERROR] Light step failed: {err}. Perturbation block stopped.', flush=True)
        log_task_timestamp('Perturbation block stopped — light not applied', 'end')
        instr_text.text = ('The lighting could not be changed.\n\n'
                           'Please wait for the researcher.')
        instr_text.draw(); win.flip()
        event.waitKeys(keyList=['space'])
        gaze_state['task'] = 'IDLE'
        return

    send_marker(71)
    log_task_timestamp(f'Perturbation block — Day {DAY}', 'end')
    instr_text.text = 'All lighting steps are complete.\n\nThank you!'
    instr_text.draw(); win.flip(); core.wait(3.0)

# =============================================================================
# EXCEL WRITER — DEDICATED SUMMARY LOGGING WORKBOOK
# =============================================================================
def save_summary_excel():
    print("Save function called")
    wb = openpyxl.Workbook()

    # --- 1. COMPUTED HIGH-LEVEL METRICS OVERVIEW SHEET ---
    ws_summary = wb.active
    ws_summary.title = "Summary"

    # Extract structural metrics vectors
    pvt_rts  = [r['Reaction Time (RT)'] for r in results['pvt_trials'] if r['Reaction Time (RT)'] is not None and r['Number of False Starts']==0]
    nb_hits  = [r for r in results['nback_trials'] if r['ResultType']=='hit']
    nb_targets=[r for r in results['nback_trials'] if r['Target vs Non-target Trial']=='Target']
    nb_nontar=[r for r in results['nback_trials'] if r['Target vs Non-target Trial']=='Non-Target']
    st_gos   = [r for r in results['stroop_trials'] if r['Trial Type (GO/NO-GO)']=='GO']
    st_nogos = [r for r in results['stroop_trials'] if r['Trial Type (GO/NO-GO)']=='NOGO']
    read_q   = results['reading_trials']

    summary_data = [
        ("Metadata Field", "Value"),
        ("Participant ID", exp_info['Participant ID']),
        ("Session", exp_info['Session']),
        ("Condition", exp_info['Condition']),
        ("Block", exp_info['Block']),
        ("Task version", exp_info['Task version']),
        ("Execution Date", exp_info['Date']),
        ("Day", f"Day {DAY}"),
        ("Condition role", CONDITION_ROLE.get(exp_info['Condition'], '')),
        ("Protocol version", PROTOCOL_VERSION),
        ("Session Start Time (UK)", SESSION_START_UK),
        ("Session End Time (UK)", uk_now_str()),
        ("Webcam Recording File", os.path.basename(filename_stem) + '_WEBCAM.mp4'
                                   if (WEBCAM_ENABLED and CV2_AVAILABLE) else "N/A (webcam disabled)"),
        ("Webcam Frames Recorded", webcam_state.get('frames_written', 'N/A')),
        ("", ""),
        ("1. Psychomotor Vigilance Task (PVT)", ""),
        ("Mean RT", statistics.mean(pvt_rts) if pvt_rts else "N/A"),
        ("Median RT", statistics.median(pvt_rts) if pvt_rts else "N/A"),
        ("Fastest RT", min(pvt_rts) if pvt_rts else "N/A"),
        ("Slowest RT", max(pvt_rts) if pvt_rts else "N/A"),
        ("RT Variability (Standard Deviation)", statistics.stdev(pvt_rts) if len(pvt_rts)>1 else 0),
        ("Number of Lapses (e.g., RT > 500 ms)", sum(r['Number of Lapses'] for r in results['pvt_trials'])),
        ("Number of False Starts (responses before stimulus)", sum(r['Number of False Starts'] for r in results['pvt_trials'])),
        ("Number of Valid Responses", len(pvt_rts)),
        ("Accuracy (% valid responses)", f"{(len(pvt_rts)/(len(results['pvt_trials']) if results['pvt_trials'] else 1))*100:.1f}%"),
        ("", ""),
        ("2. N-back Task", ""),
        ("Mean RT (Correct Targets)", statistics.mean([r['Reaction Time (Correct Targets)'] for r in nb_hits]) if nb_hits else "N/A"),
        ("Accuracy (%)", f"{(sum(1 for r in results['nback_trials'] if r == 'correct')/(len(results['nback_trials']) if results['nback_trials'] else 1))*100:.1f}%"),
        ("Hit Rate", f"{(len(nb_hits)/(len(nb_targets) if nb_targets else 1))*100:.1f}%"),
        ("Misses", sum(1 for r in results['nback_trials'] if r['ResultType']=='miss')),
        ("False Alarms", sum(1 for r in results['nback_trials'] if r['ResultType']=='false_alarm')),
        ("Correct Rejections", sum(1 for r in results['nback_trials'] if r['ResultType']=='correct_rejection')),
        ("", ""),
        ("3. Stroop Go/No-Go Task", ""),
        ("Mean GO RT", statistics.mean([r['Reaction Time (GO trials)'] for r in st_gos if r['Reaction Time (GO trials)']]) if st_gos else "N/A"),
        ("Accuracy", f"{(sum(1 for r in results['stroop_trials'] if r['Correct'])/(len(results['stroop_trials']) if results['stroop_trials'] else 1))*100:.1f}%"),
        ("Correct GO Responses", sum(1 for r in st_gos if r['ResultType']=='hit')),
        ("GO Omissions (Misses)", sum(1 for r in st_gos if r['ResultType']=='miss')),
        ("Correct NO-GO Withholding", sum(1 for r in st_nogos if r['ResultType']=='correct_rejection')),
        ("", ""),
        ("4. Reading Comprehension Task", ""),
        ("Reading Completion Time", sum(r['Reading Completion Time'] for r in read_q)),
        ("Question Response Time", sum(r['Question Response Time'] for r in read_q)),
        ("Total Task Time", sum(r['Total Task Time'] for r in read_q)),
        ("Accuracy (% Correct)", f"{(sum(r['IsCorrect'] for r in read_q)/(len(read_q) if read_q else 1))*100:.1f}%"),
        ("Number of Correct Answers", sum(r['IsCorrect'] for r in read_q)),
        ("Number of Incorrect Answers", sum(1 for r in read_q if r['IsCorrect']==0)),
        ("", ""),
        ("5. Questionnaires", "Completed on paper — see Questionnaires_PaperVersion.docx"),
    ]

    if results['pert_steps']:
        summary_data += [("", ""), (f"6. Perturbation block — Day {DAY}", "")]
        for s in results['pert_steps']:
            summary_data.append((
                f"Step {s['Step']}: {s['CCT (K)']} K / {s['Level']} ({s['Verification']})",
                f"{s['Correct per minute']} correct/min, {s['Accuracy (%)']}% acc, "
                f"comfort {s['Visual comfort']}, KSS {s['KSS']}"))

    for row in summary_data:
        ws_summary.append(row)

    # --- APPEND TRIAL RAW DATA LOGS ACROSS VISUAL SEPARATE TABS ---
    _append_raw_sheet(wb, "PVT_raw", results['pvt_trials'])
    _append_raw_sheet(wb, "NBACK_raw", results['nback_trials'])
    _append_raw_sheet(wb, "STROOP_raw", results['stroop_trials'])
    _append_raw_sheet(wb, "READING_raw", results['reading_trials'])
    _append_raw_sheet(wb, "PERT_STEPS", results['pert_steps'])
    _append_raw_sheet(wb, "ARITH_raw", results['arith_trials'])
    _append_raw_sheet(wb, "PERT_RATINGS", results['pert_ratings'])

    fp = filename_stem + '_SUMMARY.xlsx'
    wb.save(fp)
    print(f'[Task Matrix Saved] Cognitive metrics successfully compiled → {fp}')

def _append_raw_sheet(wb, name, dataset):
    if not dataset: return
    ws = wb.create_sheet(title=name)
    headers = list(dataset[0].keys())
    ws.append(headers)
    for row in dataset:
        ws.append([row[h] for h in headers])

# =============================================================================
# TASK DISPATCH TABLE  (NEW)
# =============================================================================
def run_pvt_full():
    """Short practice → real, recorded PVT."""
    run_pvt(practice=True)
    run_pvt(practice=False)

def run_nback_full(version):
    """Short practice → real, recorded N-back."""
    run_nback(version, practice=True)
    run_nback(version, practice=False)

def run_stroop_full(version):
    """Short practice → real, recorded Stroop Go/No-Go."""
    run_stroop(version, practice=True)
    run_stroop(version, practice=False)

def run_reading_full(version):
    """Short practice passage → real, recorded Reading task."""
    run_reading(version, practice=True)
    run_reading(version, practice=False)

def build_task_funcs():
    """Builds the ordered list of task callables using the chosen task
    version. Order here must match TASK_NAMES above (same indices). Each
    entry runs demo video → practice → real task in one go — see the
    run_*_full wrappers above."""
    v = exp_info['Task version']
    return [
        run_pvt_full,
        lambda: run_nback_full(v),
        lambda: run_stroop_full(v),
        lambda: run_reading_full(v),
    ]

# =============================================================================
# MAIN PIPELINE EXECUTION LOOP
# =============================================================================
if __name__ == '__main__':
    tobii_start()
    webcam_start()   # begin continuous webcam recording for the whole session
    calibration_event = ('Eye-tracker calibration (skipped)'
                         if TOBII_DUMMY_MODE or not eyetracker
                         else 'Eye-tracker calibration')
    log_task_timestamp(calibration_event, 'start')
    run_calibration(win)
    log_task_timestamp(calibration_event, 'end')

    task_funcs = build_task_funcs()
    current_index = 0

    if PERT_MODE:
        run_perturbation_block()
        current_index = len(task_funcs)        # skip the standard battery

    while current_index < len(task_funcs):
        if rest_event is not None:
            log_task_timestamp(rest_event, 'end')
            rest_event = None

        try:
            task_funcs[current_index]()
            rest_event = f'Rest / task navigation after {TASK_NAMES[current_index]}'
            log_task_timestamp(rest_event, 'start')
            action, jump_idx = show_end_of_task_screen(TASK_NAMES[current_index])
        except _JumpToTask as jt:
            # Participant/researcher picked a different task from the Task
            # Menu (opened from the pause screen, mid-task, or from the
            # end-of-task screen — including via its Pause Menu option)
            # while this task was mid-run or just finished. Any trial data
            # already collected for the abandoned task stays in `results`.
            end_task_timestamp('aborted')
            current_index = jt.task_index
            continue
        if action == 'menu':
            current_index = jump_idx
        else:
            current_index += 1

    if rest_event is not None:
        log_task_timestamp(rest_event, 'end')
        rest_event = None
    log_task_timestamp('Session shutdown — save outputs and stop recordings', 'start')

    # Save operations
    save_summary_excel()  # Saves *_SUMMARY.xlsx
    save_task_timestamps()  # Saves *_TASK_TIMESTAMPS.csv
    tobii_stop()  # Saves *_GAZE_TRACKING.xlsx
    webcam_stop()  # Saves *_WEBCAM.mp4
    lighting_shutdown()  # Neutral light after perturbation + *_LUMINAIRE_LOG.csv
    log_task_timestamp('Session shutdown — save outputs and stop recordings', 'end')
    log_task_timestamp('PsychoPy session', 'end')
    save_task_timestamps()
    task_timestamps_file.close()

    win.close()
    core.quit()
