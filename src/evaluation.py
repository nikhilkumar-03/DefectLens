
import sys
sys.path.append("src")

import numpy as np
import joblib

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    classification_report,
    confusion_matrix
)

from compare_features import load_features
from feature_extraction import extract_lbp_features


MODEL_PATH = "models/best_lbp_svm.pkl"


def evaluate_model():

    print("Loading trained model...")

    model = joblib.load(MODEL_PATH)

    print("Loading validation dataset...")

    X_val, y_val = load_features(
        "validation",
        extract_lbp_features
    )

    print("Validation data:", X_val.shape)

    print("\nGenerating predictions...")

    predictions = model.predict(X_val)

    # Overall metrics
    accuracy = accuracy_score(y_val, predictions)

    macro_precision = precision_score(
        y_val,
        predictions,
        average="macro"
    )

    macro_recall = recall_score(
        y_val,
        predictions,
        average="macro"
    )

    macro_f1 = f1_score(
        y_val,
        predictions,
        average="macro"
    )

    print("\n========== MODEL PERFORMANCE ==========")

    print(f"Accuracy:         {accuracy:.4f}")
    print(f"Macro Precision:  {macro_precision:.4f}")
    print(f"Macro Recall:     {macro_recall:.4f}")
    print(f"Macro F1 Score:   {macro_f1:.4f}")

    # Class-wise metrics
    report = classification_report(
        y_val,
        predictions,
        output_dict=True,
        zero_division=0
    )

    print("\n========== CLASS-WISE PERFORMANCE ==========")

    for class_name in model.classes_:

        metrics = report[class_name]

        print(f"\n{class_name}")
        print(f"Precision: {metrics['precision']:.4f}")
        print(f"Recall:    {metrics['recall']:.4f}")
        print(f"F1 Score:  {metrics['f1-score']:.4f}")
        print(f"Support:   {metrics['support']}")

    # Confusion matrix
    cm = confusion_matrix(
        y_val,
        predictions,
        labels=model.classes_
    )

    print("\n========== CONFUSION MATRIX ==========")
    print("Class order:", model.classes_)
    print(cm)

    return {
        "accuracy": accuracy,
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1": macro_f1,
        "classification_report": report,
        "confusion_matrix": cm,
        "classes": model.classes_,
        "y_true": y_val,
        "y_pred": predictions
    }


if __name__ == "__main__":

    evaluate_model()
