
import os
import xml.etree.ElementTree as ET
import numpy as np

from preprocessing import extract_defect_regions
from feature_extraction import extract_combined_features

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)
import joblib


BASE_DIR = "dataset/NEU-DET"


def load_dataset(split):
    image_dir = os.path.join(BASE_DIR, split, "images")
    annotation_dir = os.path.join(BASE_DIR, split, "annotations")

    X, y = [], []

    for filename in os.listdir(annotation_dir):
        if not filename.endswith(".xml"):
            continue

        xml_path = os.path.join(annotation_dir, filename)
        root = ET.parse(xml_path).getroot()

        image_name = root.findtext("filename")

        if not os.path.splitext(image_name)[1]:
            image_name += ".jpg"

        image_path = None

        for class_name in os.listdir(image_dir):
            candidate = os.path.join(image_dir, class_name, image_name)
            if os.path.exists(candidate):
                image_path = candidate
                break

        if image_path is None:
            continue

        regions = extract_defect_regions(image_path, xml_path)

        for item in regions:
            features = extract_combined_features(item["region"])
            X.append(features)
            y.append(item["label"])

    return np.array(X), np.array(y)


if __name__ == "__main__":

    X_train, y_train = load_dataset("train")
    X_val, y_val = load_dataset("validation")

    print("Training:", X_train.shape)
    print("Validation:", X_val.shape)

    # Model 1: Support Vector Machine
    svm_model = make_pipeline(
        StandardScaler(),
        SVC(kernel="rbf", C=10, gamma="scale")
    )

    print("\nTraining SVM...")
    svm_model.fit(X_train, y_train)

    svm_predictions = svm_model.predict(X_val)

    print("\n===== SVM RESULTS =====")
    print("Accuracy:", accuracy_score(y_val, svm_predictions))
    print(classification_report(y_val, svm_predictions))
    print("Confusion Matrix:\n", confusion_matrix(y_val, svm_predictions))

    os.makedirs("models", exist_ok=True)
    joblib.dump(svm_model, "models/svm_model.pkl")

    # Model 2: Random Forest
    rf_model = RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        n_jobs=-1
    )

    print("\nTraining Random Forest...")
    rf_model.fit(X_train, y_train)

    rf_predictions = rf_model.predict(X_val)

    print("\n===== RANDOM FOREST RESULTS =====")
    print("Accuracy:", accuracy_score(y_val, rf_predictions))
    print(classification_report(y_val, rf_predictions))
    print("Confusion Matrix:\n", confusion_matrix(y_val, rf_predictions))

    joblib.dump(rf_model, "models/random_forest_model.pkl")
