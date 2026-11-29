import os
import re
from datetime import datetime
NUM_EEG_CHANNELS = 30
EEG_FS = 250
EEG_EXCLUDE_CHANNELS = ('M1', 'M2')

HOME_DATA_ROOT = 'data/home_tested_data'
RAW_DATA_ROOT = 'raw_data'

LABEL_TASK = 'N-back'
LABEL_TASKS = ('PVT', 'N-back', 'Stroop')
ALL_TASKS = ('PVT', 'N-back', 'Stroop', 'Reading')
LABEL_MAX_GAP_SECONDS = 30

QUESTIONNAIRE_TASK_GROUPS = (('PVT', 'N-back'), ('Stroop', 'Reading'))
TLX_COLUMNS_BY_GROUP = ((1, 2), (3, 4))
RATINGS_CSV = 'raw_data/Lighting_Study_Subjective_Ratings_Data.csv'
LIGHTING_DOC = 'raw_data/Participant_session_lighting_condition_and_description.docx'

GROUP_BY = 'session'
EXCLUDE_SESSIONS = ()
REPLAY_SESSION = 'user_3_20_10_2026_test_2'
BASE_MODEL_HOME_SESSION = 'user_3_20_10_2026_test_1'
 
SESSION_NAME_FORMAT = 'user_<n>_<DD>_<MM>_<YYYY>_test_<n>'
_SESSION_NAME_PATTERN = re.compile(r'^user_(\d+)_(\d{2})_(\d{2})_(\d{4})_test_(\d+)$')
_OLD_DATE_ONLY_PATTERN = re.compile(r'^(\d{2})_(\d{2})_(\d{4})_Test$', re.IGNORECASE)

def parse_session_name(name):
    match = _SESSION_NAME_PATTERN.match(name)
    if not match:
        return None

    user_number, day, month, year, test_number = match.groups()
    try:
        date = datetime(int(year), int(month), int(day)).date()
    except ValueError:
        return None # Date is in wrong format

    return {'user': f'user_{int(user_number)}', 'user_number': int(user_number), 'date': date, 'test_number': int(test_number)}


def validate_session_name(name):
    # Returns None if the name is fine, otherwise a message saying what is wrong
    if parse_session_name(name) is not None:
        return None
 
    old_style = _OLD_DATE_ONLY_PATTERN.match(name)
    if old_style:
        day, month, year = old_style.groups()
        return (f"session folder '{name}' has only a date. Rename it to user_<n>_{day}_{month}_{year}_test_<n> "
                "(fill in the user and test numbers).")
 
    return f"session folder '{name}' doesn't match {SESSION_NAME_FORMAT} (it should be like user_1_23_07_2026_test_1)."

def session_group_id(name, group_by = None):
    group_by = group_by or GROUP_BY
    if group_by == 'user':
        parsed = parse_session_name(name)

        if parsed is not None:
            return parsed['user']

    return name

def check_session_folders(root = HOME_DATA_ROOT):
    if not os.path.isdir(root):
        print(f"{root} doesn't exist")
        return

    folders = sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d)))
    if not folders:
        print(f"No sessions found in folder {root}")
        return

    issues = 0
    for name in folders:
        parsed = parse_session_name(name)
        if parsed:
            print(f"{name}  ->  {parsed['user']}, {parsed['date']:%d %b %Y}, test {parsed['test_number']}")
        else:
            issues += 1
            print(f"WARN {validate_session_name(name)}")

    users = {parsed['user'] for parsed in (parse_session_name(n) for n in folders) if parsed}
    print(f"\n{len(folders)} folders, {issues} to fix, {len(users)} unique users.")

    if GROUP_BY == 'user' and len(users) < 2:
        print('The LSTM needs at least 2 users to train')

if __name__ == "__main__":
    check_session_folders()