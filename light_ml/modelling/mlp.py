from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import GroupShuffleSplit
from sklearn.impute import SimpleImputer
from imblearn.under_sampling import RandomUnderSampler
from imblearn.over_sampling import SMOTE

import os
import joblib
import numpy as np
from datetime import datetime

from light_ml.data_preprocessing.dataset import gaze_data, format_open_source_data, load_home_tested_data, combine_home_tested_data, create_main_eeg_dataset, create_main_dataset, create_home_only_dataset, all_feature_columns, home_eeg_channel_names
from light_ml.config import NUM_EEG_CHANNELS, HOME_DATA_ROOT, BASE_MODEL_HOME_SESSION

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
    x_combined, y_combined, combined_subject_ids = create_main_dataset(clare_path, home_tested_path)

    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, test_idx = next(gss.split(x_combined, y_combined, groups=combined_subject_ids))
    
    x_train = x_combined[train_idx]
    x_test = x_combined[test_idx]
    y_train = y_combined[train_idx]
    y_test = y_combined[test_idx]

    train_ids = combined_subject_ids[train_idx]
    test_ids = combined_subject_ids[test_idx]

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

    #rus = RandomUnderSampler(random_state=42)
    #x_train_scaled, y_train = rus.fit_resample(x_train_scaled, y_train)
    
    train_is_home = (train_ids == 'Home_User')
 
    x_resampled_parts = []
    y_resampled_parts = []
    for origin_name, origin_mask in [('CLARE', ~train_is_home), ('Home', train_is_home)]:
        if origin_mask.sum() == 0:
            continue
 
        x_origin = x_train_scaled[origin_mask]
        y_origin = y_train[origin_mask]
 
        minority_count = np.bincount(y_origin).min() if len(np.unique(y_origin)) > 1 else 0
        if minority_count < 2:
            # Not enough minority samples in this origin to build neighbours from
            print(f"Skipping SMOTE for {origin_name}: not enough minority samples")
            x_resampled_parts.append(x_origin)
            y_resampled_parts.append(y_origin)
            continue
 
        smote = SMOTE(random_state=42, k_neighbors=min(5, minority_count - 1))
        x_res, y_res = smote.fit_resample(x_origin, y_origin)
        x_resampled_parts.append(x_res)
        y_resampled_parts.append(y_res)
 
    x_train_scaled = np.vstack(x_resampled_parts)
    y_train = np.concatenate(y_resampled_parts)

    # Train the Logistic Regression classifier, configure hyperparameters
    classifier = MLPClassifier(
        hidden_layer_sizes = (64, 32), # Two hidden layers, 64 neurons, 32 neurons
        activation = 'relu', # Standard activation function, prevents "vanishing features (gradients)"
        solver = 'adam',
        max_iter = 2, # No of epochs (iterations), set as 2 to generalise and prevent overfitting
        random_state = 42,
        verbose = True, # Automatically print each iterations progress,
        learning_rate_init=0.0001,
        early_stopping=True, 
        validation_fraction = 0.15,
        n_iter_no_change = 15, # Increase iteration change requirement
        )

    classifier.fit(x_train_scaled, y_train)

    # Evaluate the model
    testing_pred_y = classifier.predict(x_test_scaled)
    accuracy = accuracy_score(y_test, testing_pred_y)

    print(f"Model Accuracy: {accuracy * 100:.2f}%")
    print(classification_report(y_test, testing_pred_y))

    is_home = (test_ids == 'Home_User')
    for source_name, source_mask in [('CLARE', ~is_home), ('Home-tested', is_home)]:
        if source_mask.sum() == 0:
            print(f"{source_name}: no test rows in this split")
            continue
        source_accuracy = accuracy_score(y_test[source_mask], testing_pred_y[source_mask])
        print(f"{source_name} test accuracy: {source_accuracy * 100:.2f}% ({source_mask.sum()} rows)")
        print(classification_report(y_test[source_mask], testing_pred_y[source_mask], zero_division = 0))

    # Save model
    joblib.dump(classifier, 'models/master_data_model.pkl')
    joblib.dump(scaler, 'models/master_data_scaler.pkl')
    joblib.dump(imputer, 'models/master_data_imputer.pkl')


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
def transfer_learning_home_data(data_path, model_path = 'models/master_data_model.pkl', scaler_path = 'models/master_data_scaler.pkl', imputer_path = 'models/master_data_imputer.pkl', num_eeg_channels = NUM_EEG_CHANNELS, output_path = None):
    x_home, y_home, home_ids, event_ids = create_home_only_dataset(data_path, num_eeg_channels = num_eeg_channels)

    classifier = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    imputer = joblib.load(imputer_path)

    expected_features = len(all_feature_columns(home_eeg_channel_names(num_eeg_channels)))
    if hasattr(scaler, 'n_features_in_') and scaler.n_features_in_ != expected_features:
        raise ValueError(
            f"Mismatch: Model is made for {num_eeg_channels} channels."
        )

    x_home_imputed = imputer.transform(x_home)
    x_home_scaled = scaler.transform(x_home_imputed)

    gss = GroupShuffleSplit(n_splits = 1, test_size = 0.2, random_state = 42)
    train_idx, test_idx = next(gss.split(x_home_scaled, y_home, groups = event_ids))
    x_train, x_test = x_home_scaled[train_idx], x_home_scaled[test_idx]
    y_train, y_test = y_home[train_idx], y_home[test_idx]

    # The majority class heavy training fold requires SMOTE to not always predict the majority class

    minority_count = np.bincount(y_train).min() if len(np.unique(y_train)) > 1 else 0
    if minority_count < 2:
        print("Skipping SMOTE for home fine tune: not enough minority samples")
    else:
        smote = SMOTE(random_state = 42, k_neighbors = min(5, minority_count - 1))
        x_train, y_train = smote.fit_resample(x_train, y_train)

    classifier.warm_start = True
    classifier.max_iter = 50
    classifier.alpha = 0.1
    classifier.n_iter_no_change = 500
    classifier.fit(x_train, y_train)

    y_pred = classifier.predict(x_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Fine-tuned model accuracy on home data: {accuracy * 100:.2f}%")
    print(classification_report(y_test, y_pred, zero_division=0))

    if output_path is None:
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        output_path = f'models/fine_tuned_home_model_{timestamp}.pkl'
    joblib.dump(classifier, output_path)

    joblib.dump(classifier, 'models/fine_tuned_home_model.pkl')

    return classifier
    # Format data
    
    # Load classifier
    # Load scaler

    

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
    home_dataset_path = os.path.join(HOME_DATA_ROOT, BASE_MODEL_HOME_SESSION)
    sam_40_dataset_path = 'data/open_source_data/sam_40_dataset/raw_data'
    # Evaluate model performance
    open_source_data_ml_model(clare_dataset_path, home_dataset_path)

    # IGNORE ALL corresponding functions
    
    # home_tested_data_ml_model(home_dataset_path)
    # open_source_eeg_data_ml_model(sam_40_dataset_path, home_dataset_path)

    # transfer_learning_home_data(home_dataset_path)
    
    # train_pre_trained_open_source_classififer(sam_40_dataset_path)

    # eeg_df, ecg_df, gaze_df, nback_df = load_home_tested_data('home_tested_data/23_07_2026_Test')

    # combined_df = combine_home_tested_data(eeg_df, gaze_df, nback_df)
    # print(combined_df['Reaction Time (Correct Targets)'].isna().sum())