"""
Model Training Module
Trains a Logistic Regression model.
"""

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

def train_model(X, y):
    # Split data into training and test sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Initialize Logistic Regression model
    model = LogisticRegression()

    # Train the model
    model.fit(X_train, y_train)

    return model, X_test, y_test
