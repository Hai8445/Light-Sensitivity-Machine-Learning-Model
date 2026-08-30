import pandas as pd
from sklearn.model_selection import train_test_split
from data_cleaning.data_cleaning import interpolate_missing_values
# Load data
# data = pd.read_csv("")

# Independent variables are the user biometrics
independent_variables = ['', '']
# Dependant variables are the variables you measure
dependant_variables = ['', '']

# Split data into training and testing sets
# def data_splitting(data = data):
#     input_data = data.drop[dependant_variables]
#     output_data = data[dependant_variables]

#     x_train, x_test, y_train, y_test = train_test_split(input_data, output_data, test_size= 0.2, random_state = 100)

#     return x_train, x_test, y_train, y_test

def gaze_data(file):
    data = pd.read_csv(file)
    data = interpolate_missing_values(data, user_col = 'Participant ID')

    gaze_features = ['gaze_x_norm', 'gaze_y_norm', 'left_pupil_mm', 'right_pupil_mm']
    data = data.dropna(subset=gaze_features)

    x = data[gaze_features]

    y = data['task']

    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=100)

    return x_train, x_test, y_train, y_test