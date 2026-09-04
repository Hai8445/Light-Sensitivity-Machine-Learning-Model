# Future note: Find out which type of regression is best for this, likely logistric regression as we will be using classification
# Multi class classification might be required too
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import StandardScaler
import numpy as np

from data_cleaning.data_prep import gaze_data, format_open_source_data
def open_source_data_ml_model(data_path):
    x_train, x_test, y_train, y_test = format_open_source_data(data_path)

    # Flatten the tables to 1D
    y_train = np.ravel(y_train)
    y_test = np.ravel(y_test)

    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train)
    x_test_scaled = scaler.transform(x_test)

    # Train the Logistic Regression classifier, configure hyperparameters
    classifier = LogisticRegression(
        C = 0.1, # Increase regularisation
        penalty = 'l2', # Regularisation technique
        solver = 'lbfgs',
        class_weight = 'balanced', # Adjust data if you don't have an even amount of data
        max_iter=1000, # Prevent too much data input
        
        )

    classifier.fit(x_train_scaled, y_train)

    # Evaluate the model
    testing_pred_y = classifier.predict(x_test_scaled)
    accuracy = accuracy_score(y_test, testing_pred_y)

    print(f"Model Accuracy: {accuracy * 100:.2f}%")
    print(classification_report(y_test, testing_pred_y))
    

open_source_data_ml_model('open_source_data/sam_40_dataset/sam_40_dataset/raw_data')

# def linear_regression():
#     x_train, x_test, y_train, y_test = data_splitting()
#     lr.fit(x_train, y_train)
#     training_pred_y = lr.predict(x_train)
#     testing_pred_y = lr.predict(x_test)

def gaze_classifier(file):
    x_train, x_test, y_train, y_test = gaze_data(file)
    classifier = LogisticRegression(max_iter = 1000)
    classifier.fit(x_train, y_train)

    testing_pred_y = classifier.predict(x_test)

    accuracy = accuracy_score(y_test, testing_pred_y)
    print(f"Model Accuracy: {accuracy * 100:.2f}%")
    print(classification_report(y_test, testing_pred_y))

    return classifier
# Evaluate model performance
# model = gaze_classifier("home_tested_data/P1_S1_C1_Standard_BlockA_V1_2026-08-11_GAZE_TRACKING(Continuous_Gaze_Stream).csv")
