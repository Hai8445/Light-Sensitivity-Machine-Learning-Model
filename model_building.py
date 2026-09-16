from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from imblearn.under_sampling import RandomUnderSampler

from sklearn.impute import SimpleImputer

import joblib
import numpy as np

from data_cleaning.data_prep import gaze_data, format_open_source_data, load_home_tested_data, combine_home_tested_data, create_main_eeg_dataset, create_main_dataset

def home_tested_data_ml_model(data_path):
    eeg_df, ecg_df, gaze_df, nback_df = load_home_tested_data(data_path)
    combined_df = combine_home_tested_data(eeg_df, ecg_df, gaze_df, nback_df)

    # Define features
    x = combined_df.drop(columns = ['Reaction Time (Correct Targets)'])
    # Define label
    y = combined_df['Reaction Time (Correct Targets)']

    # Check reaction speed, 1 if slow, 0 otherwise
    median_reaction_speed = y.median()
    y_class = (y > median_reaction_speed).astype(int)

    x.columns = x.columns.astype(str)
    x_train, x_test, y_train, y_test = train_test_split(x, y_class, test_size=0.2, random_state=42)

    # Split and scale data
    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train)
    x_test_scaled = scaler.transform(x_test)

    # Train model
    classifier = LogisticRegression(
        # Configure hyperparameters
        C = 0.1, 
        penalty = 'l2', 
        solver = 'lbfgs',
        class_weight = 'balanced', 
        max_iter = 1000
    )

    classifier.fit(x_train_scaled, y_train)

    testing_pred_y = classifier.predict(x_test_scaled)
    accuracy = accuracy_score(y_test, testing_pred_y)
    print(f"Model Accuracy: {accuracy * 100:.2f}%")
    print(classification_report(y_test, testing_pred_y))


def open_source_data_ml_model(clare_path, home_tested_path):
    x_train, x_test, y_train, y_test = create_main_dataset(clare_path, home_tested_path)

    # Flatten the tables to 1D
    y_train = np.ravel(y_train)
    y_test = np.ravel(y_test)

    imputer = SimpleImputer(strategy = 'mean', keep_empty_features = True)
    x_train_imputed = imputer.fit_transform(x_train)
    # Data is already fit
    x_test_imputed = imputer.transform(x_test)

    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train_imputed)
    x_test_scaled = scaler.transform(x_test_imputed)

    rus = RandomUnderSampler(random_state=42)
    x_train_scaled, y_train = rus.fit_resample(x_train_scaled, y_train)

    # Train the Logistic Regression classifier, configure hyperparameters
    classifier = MLPClassifier(
        hidden_layer_sizes = (64, 32), # Two hidden layers, 64 neurons, 32 neurons
        activation = 'relu', # Standard activation function, prevents "vanishing features (gradients)"
        solver = 'adam',
        max_iter = 5000, # No of epochs (iterations)
        random_state = 42,
        verbose = True, # Automatically print each iterations progress,
        learning_rate_init=0.0001
        )

    classifier.fit(x_train_scaled, y_train)

    # Evaluate the model
    testing_pred_y = classifier.predict(x_test_scaled)
    accuracy = accuracy_score(y_test, testing_pred_y)

    print(f"Model Accuracy: {accuracy * 100:.2f}%")
    print(classification_report(y_test, testing_pred_y))

    # Save model
    joblib.dump(classifier, 'models/master_data_model.pkl')
    joblib.dump(scaler, 'models/master_data_scaler.pkl')

def open_source_eeg_data_ml_model(open_source_path, home_tested_path):
    x_train, x_test, y_train, y_test = create_main_eeg_dataset(open_source_path, home_tested_path)

    # Flatten the tables to 1D
    y_train = np.ravel(y_train)
    y_test = np.ravel(y_test)

    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train)
    x_test_scaled = scaler.transform(x_test)

    rus = RandomUnderSampler(random_state=42)
    x_train_scaled, y_train = rus.fit_resample(x_train_scaled, y_train)

    # Train the Logistic Regression classifier, configure hyperparameters
    classifier = MLPClassifier(
        hidden_layer_sizes = (64, 32), # Two hidden layers, 64 neurons, 32 neurons
        activation = 'relu', # Standard activation function, prevents "vanishing features (gradients)"
        solver = 'adam',
        max_iter = 500, # No of epochs (iterations)
        random_state = 42,
        verbose = True # Automatically print each iterations progress 
        )

    classifier.fit(x_train_scaled, y_train)

    # Evaluate the model
    testing_pred_y = classifier.predict(x_test_scaled)
    accuracy = accuracy_score(y_test, testing_pred_y)

    print(f"Model Accuracy: {accuracy * 100:.2f}%")
    print(classification_report(y_test, testing_pred_y))

    # Save model
    joblib.dump(classifier, 'models/master_eeg_model.pkl')
    joblib.dump(scaler, 'models/master_scaler.pkl')
    
# Call pre trained model and run data through it
def train_pre_trained_open_source_classififer(data_path):
    # Format data
    _, x_test, _, y_test = format_open_source_data(data_path)

    # Load classifier
    loaded_classifier = joblib.load('models/open_source_model.pkl')
    # Load scaler
    loaded_scaler = joblib.load('models/scaler.pkl')

    x_test_scaled = loaded_scaler.transform(x_test)
    predictions = loaded_classifier.predict(x_test_scaled)

    return predictions
    
def gaze_classifier(file):
    # Ignore this function 
    # Trains gaze data alone
    # Made to ensure the gaze data is suitable for an ml model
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

if __name__ == "__main__":
    # Data paths 
    clare_dataset_path = 'data/open_source_data/CLARE_dataset'
    home_dataset_path = 'data/home_tested_data/23_07_2026_Test'
    sam_40_dataset_path = 'data/open_source_data/sam_40_dataset/raw_data'
    # Evaluate model performance
    # home_tested_data_ml_model(home_dataset_path)
    # open_source_eeg_data_ml_model(sam_40_dataset_path, home_dataset_path)
    open_source_data_ml_model(clare_dataset_path, home_dataset_path)
    
    # train_pre_trained_open_source_classififer(sam_40_dataset_path)

    # eeg_df, ecg_df, gaze_df, nback_df = load_home_tested_data('home_tested_data/23_07_2026_Test')

    # combined_df = combine_home_tested_data(eeg_df, gaze_df, nback_df)
    # print(combined_df['Reaction Time (Correct Targets)'].isna().sum())