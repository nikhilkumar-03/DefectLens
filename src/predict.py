
import joblib
import numpy as np
import xml.etree.ElementTree as ET

from pathlib import Path

from feature_extraction import extract_lbp_features
from preprocessing import extract_defect_regions


# Project paths
MODEL_PATH = Path("models/best_lbp_svm.pkl")

ANNOTATION_DIR = Path(
    "dataset/NEU-DET/validation/annotations"
)

IMAGE_DIR = Path(
    "dataset/NEU-DET/validation/images"
)


def load_model():
    """Load the trained LBP + SVM model."""

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}"
        )

    return joblib.load(MODEL_PATH)


def find_image(annotation_path):
    """
    Find the image corresponding to an XML annotation.
    Reads the filename directly from the XML file.
    """

    root = ET.parse(annotation_path).getroot()

    image_name = root.findtext("filename")

    if not image_name:
        return None

    image_name = Path(image_name).name

    if not Path(image_name).suffix:
        image_name += ".jpg"

    # Search inside all class folders
    for class_folder in IMAGE_DIR.iterdir():

        if not class_folder.is_dir():
            continue

        candidate = class_folder / image_name

        if candidate.exists():
            return candidate

    return None


def predict_defect(image, model=None):
    """
    Predict the defect class from a 128x128
    grayscale defect region.
    """

    if image is None or image.shape != (128, 128):
        raise ValueError(
            "Expected a grayscale image of shape (128, 128)."
        )

    if model is None:
        model = load_model()

    # Extract LBP features
    features = extract_lbp_features(image)

    features = np.asarray(features).reshape(1, -1)

    # Predict defect class
    predicted_class = model.predict(features)[0]

    # Get SVM decision scores
    decision_scores = model.decision_function(features)[0]

    return {
        "predicted_class": predicted_class,
        "decision_scores": decision_scores
    }


if __name__ == "__main__":

    if not ANNOTATION_DIR.exists():
        raise FileNotFoundError(
            f"Annotation directory not found: {ANNOTATION_DIR}"
        )

    if not IMAGE_DIR.exists():
        raise FileNotFoundError(
            f"Image directory not found: {IMAGE_DIR}"
        )

    xml_files = sorted(ANNOTATION_DIR.glob("*.xml"))

    if not xml_files:
        print("No validation annotations found.")

    else:

        annotation_path = None
        image_path = None

        print("Searching for a valid image-annotation pair...")

        # Skip annotations whose images are missing
        for xml_file in xml_files:

            candidate = find_image(xml_file)

            if candidate is not None:
                annotation_path = xml_file
                image_path = candidate
                break

        if annotation_path is None:

            print("No matching image-annotation pair found.")

        else:

            print("\nAnnotation:", annotation_path.name)
            print("Image:", image_path)

            # Extract annotated defect regions
            regions = extract_defect_regions(
                image_path,
                annotation_path
            )

            if not regions:

                print("No valid defect regions found.")

            else:

                model = load_model()

                print("\n===== PREDICTION RESULTS =====")

                for index, item in enumerate(regions):

                    result = predict_defect(
                        item["region"],
                        model
                    )

                    print(f"\nRegion {index + 1}")
                    print("Actual class:", item["label"])
                    print(
                        "Predicted class:",
                        result["predicted_class"]
                    )
                    print(
                        "Decision scores:",
                        result["decision_scores"]
                    )
