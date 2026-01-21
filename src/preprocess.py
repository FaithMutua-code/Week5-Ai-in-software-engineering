"""
Data Preprocessing Module
Handles missing values, feature scaling, and data preparation.
"""

import pandas as pd
from sklearn.preprocessing import StandardScaler

def preprocess_data(file_path):
    # Load dataset
    data = pd.read_csv(file_path)

    # Separate features and target
    X = data.drop("readmitted", axis=1)
    y = data["readmitted"]

    # Handle missing values (mean imputation)
    X.fillna(X.mean(), inplace=True)

    # Normalize numerical features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    return X_scaled, y
