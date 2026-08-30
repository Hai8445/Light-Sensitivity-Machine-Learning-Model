# Future note: Find out which type of regression is best for this, likely logistric regression as we will be using classification
# Multi class classification might be required too
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from data_cleaning.data_prep import gaze_data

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
model = gaze_classifier("data/P1_S1_C1_Standard_BlockA_V1_2026-08-11_GAZE_TRACKING(Continuous_Gaze_Stream).csv")
