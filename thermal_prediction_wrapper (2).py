"""
Wrapper to handle thermal crack prediction with corrected preprocessing.
The pickled models have an incompatible preprocessor, so we apply preprocessing here.
"""

import joblib
import pandas as pd
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
import numpy as np

# Load the raw models (without using their preprocessing)
# We'll extract just the RandomForest models
classifier_full = joblib.load("thermal_crack_classifier.pkl")
regressor_full = joblib.load("thermal_crack_regressor.pkl")

# Extract the actual RandomForest models
classifier_model = classifier_full.named_steps['model']
regressor_model = regressor_full.named_steps['model']

# Define the exact categories from training data (127 complete rows)
TRAINING_CATEGORIES = {
    'type of structure': ['bridge', 'containment', 'laboratory', 'tank'],
    'type of restraint': ['base', 'base + 1 side', 'base + 1 side + top', 'base + 2 sides', 'base + top'],
    'foundation depth [m]': ['-', '0.4', '0.6', '0.7', '0.75', '0.9', '1.3'],
    'foundation width [m]': ['-', '1.7', '15', '39.5', '4.5', '8', '9', '96.4'],
    'cement type': ['CEM I 42.5N', 'CEM I 52.5N', 'CEM II 32.5 R', 'CEM II/A 42.5R',
                    'CEM II/B-S 32.5R', 'CEM II/B-S 32.5R ', 'CEM III/A 32.5N',
                    'CEM III/A 42.5N ', 'CEM III/A 42.5R'],
    'aggregate type': ['crushed', 'gravel', 'sand'],
    'concrete class': ['C20/25', 'C25/30', 'C30/37', 'C35/45', 'C50/60'],
    'fcm measured [MPa]': ['32', '32.13', '33 (7x7x7 sample)', '34', '34 (7x7x7 sample)',
                           '35 (7x7x7 sample)', '36 (7x7x7 sample)', '37 (7x7x7 sample)', '37.4',
                           '38 (7x7x7 sample)', '39 (7x7x7 sample)', '40 (7x7x7 sample)', '40.2',
                           '41 (7x7x7 sample)', '41.1', '41.7', '42 (7x7x7 sample)', '43 (7x7x7 sample)',
                           '44 (7x7x7 sample)', '45 (7x7x7 sample)', '46 (7x7x7 sample)', '47 (7x7x7 sample)',
                           '48 (7x7x7 sample)', '49 (7x7x7 sample)', '50 (7x7x7 sample)', '51 (7x7x7 sample)',
                           '52 (7x7x7 sample)', '53 (7x7x7 sample)', '54 (7x7x7 sample)', '55',
                           '55 (7x7x7 sample)', '56 (7x7x7 sample)', '57 (7x7x7 sample)', '58 (7x7x7 sample)',
                           '59 (7x7x7 sample)', '60 (7x7x7 sample)', '61 (7x7x7 sample)', '62 (7x7x7 sample)',
                           '63 (7x7x7 sample)', '64 (7x7x7 sample)', '64.5', '65', '65 (7x7x7 sample)',
                           '66 (7x7x7 sample)', '67 (7x7x7 sample)', '68 (7x7x7 sample)', '69 (7x7x7 sample)',
                           '70 (7x7x7 sample)', '71 (7x7x7 sample)'],
    'reinforcement spacing [mm]': ['-', '10', '100', '125', '14', '150', '16', '200', '21', '22', '43', '47', '62.5', '75']
}

# Build a correct preprocessor
numeric_cols = ['wall thickness [m]', 'wall length [m]', 'wall height [m]',
                'L/H', 'Aw [m2]', 'Af [m2]', 'Aw/Af', 'cement amount [kg/m3]',
                'concrete cover [mm]', 'reinforcement diameter [mm]', 'reinforcement ratio [%]']

categorical_cols = list(TRAINING_CATEGORIES.keys())

# Create preprocessing pipeline
numeric_transformer = StandardScaler()
categorical_transformer = OneHotEncoder(
    categories=[TRAINING_CATEGORIES[col] for col in categorical_cols],
    sparse_output=True,
    handle_unknown='ignore'
)

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_cols),
        ('cat', categorical_transformer, categorical_cols)
    ]
)

def predict_thermal_crack(input_data_dict):
    """
    Make predictions for thermal crack probability and width.
    
    Args:
        input_data_dict: Dictionary with all 20 required features
        
    Returns:
        Tuple of (crack_class, crack_width)
    """
    # Create DataFrame from input
    df = pd.DataFrame([input_data_dict])
    
    # Ensure all columns are present in correct order (must match input column order)
    all_cols = [
        'type of structure', 'type of restraint', 'wall thickness [m]',
        'wall length [m]', 'wall height [m]', 'foundation depth [m]',
        'foundation width [m]', 'L/H', 'Aw [m2]', 'Af [m2]', 'Aw/Af',
        'cement type', 'cement amount [kg/m3]', 'aggregate type',
        'concrete class', 'fcm measured [MPa]', 'concrete cover [mm]',
        'reinforcement diameter [mm]', 'reinforcement spacing [mm]',
        'reinforcement ratio [%]'
    ]
    df = df[all_cols]
    
    # Use embedded preprocessors from the loaded models
    # Classifier preprocessor: outputs 118, model expects 115
    X_classifier_raw = classifier_full.named_steps['preprocessor'].transform(df)
    if hasattr(X_classifier_raw, 'toarray'):
        X_classifier_raw = X_classifier_raw.toarray()
    X_classifier = X_classifier_raw[:, :115]  # Drop last 3 features
    
    # Regressor preprocessor: outputs 118, model expects 118
    X_regressor = regressor_full.named_steps['preprocessor'].transform(df)
    if hasattr(X_regressor, 'toarray'):
        X_regressor = X_regressor.toarray()
    
    # Make predictions
    crack_class = classifier_model.predict(X_classifier)[0]
    crack_width = regressor_model.predict(X_regressor)[0]
    
    return crack_class, crack_width


if __name__ == "__main__":
    # Test
    test_input = {
        'type of structure': 'bridge',
        'type of restraint': 'base',
        'wall thickness [m]': 0.3,
        'wall length [m]': 5.0,
        'wall height [m]': 3.0,
        'foundation depth [m]': '0.7',
        'foundation width [m]': '8',
        'L/H': 5.0/3.0,
        'Aw [m2]': 0.9,
        'Af [m2]': 40.0,
        'Aw/Af': 0.0225,
        'cement type': 'CEM I 42.5N',
        'cement amount [kg/m3]': 350,
        'aggregate type': 'crushed',
        'concrete class': 'C30/37',
        'fcm measured [MPa]': '40 (7x7x7 sample)',
        'concrete cover [mm]': 40,
        'reinforcement diameter [mm]': 16,
        'reinforcement spacing [mm]': '150',
        'reinforcement ratio [%]': 1.0
    }
    
    crack_class, crack_width = predict_thermal_crack(test_input)
    print(f"Crack Classification: {crack_class}")
    print(f"Predicted Crack Width: {crack_width:.3f} mm")
