"""
Model Evaluation Module
Calculates precision, recall, and confusion matrix.
"""

from sklearn.metrics import precision_score, recall_score, confusion_matrix

def evaluate_model(model, X_test, y_test):
    # Generate predictions
    predictions = model.predict(X_test)

    # Calculate evaluation metrics
    precision = precision_score(y_test, predictions)
    recall = recall_score(y_test, predictions)
    cm = confusion_matrix(y_test, predictions)

    print("Confusion Matrix:")
    print(cm)
    print("Precision:", round(precision, 2))
    print("Recall:", round(recall, 2))
