
import os
import xml.etree.ElementTree as ET
import numpy as np

from train import BASE_DIR
from preprocessing import extract_defect_regions
from feature_extraction import (
    extract_hog_features,
    extract_lbp_features,
    extract_combined_features
)

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)


def load_features(split, feature_function):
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
            X.append(feature_function(item["region"]))
            y.append(item["label"])

    return np.array(X), np.array(y)


def compare_feature_sets():

    experiments = {
        "HOG only": extract_hog_features,
        "LBP only": extract_lbp_features,
        "HOG + LBP": extract_combined_features
    }

    for name, feature_function in experiments.items():

        print(f"\nRunning experiment: {name}")

        X_train, y_train = load_features("train", feature_function)
        X_val, y_val = load_features("validation", feature_function)

        model = make_pipeline(
            StandardScaler(),
            SVC(kernel="rbf", C=10, gamma="scale")
        )

        model.fit(X_train, y_train)
        predictions = model.predict(X_val)

        accuracy = accuracy_score(y_val, predictions)
        macro_f1 = f1_score(y_val, predictions, average="macro")

        print("Feature set:", name)
        print(f"Accuracy: {accuracy:.4f}")
        print(f"Macro F1: {macro_f1:.4f}")

        if name == "LBP only":

            print("\nClassification Report:")
            print(classification_report(y_val, predictions))

            print("\nConfusion Matrix:")
            print(confusion_matrix(y_val, predictions))


if __name__ == "__main__":
    compare_feature_sets()
