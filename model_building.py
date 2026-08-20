# Future note: Find out which type of regression is best for this, likely logistric regression as we will be using classification
# Multi class classification might be required too
from sklearn.linear_model import LinearRegression
from data_cleaning.data_prep import data_splitting

lr = LinearRegression()
def linear_regression():
    x_train, x_test, y_train, y_test = data_splitting()
    lr.fit(x_train, y_train)
    training_pred_y = lr.predict(x_train)
    testing_pred_y = lr.predict(x_test)

# Evaluate model performance
