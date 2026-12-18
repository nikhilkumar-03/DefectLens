
import streamlit as st
import cv2
import numpy as np
import pandas as pd
import joblib

from PIL import Image
from pathlib import Path
from skimage.feature import local_binary_pattern


# Page configuration
st.set_page_config(
    page_title="DefectLens",
    page_icon="🔍",
    layout="wide"
)


MODEL_PATH = Path("models/best_lbp_svm.pkl")


# Load model once
@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


# LBP feature extraction
def extract_lbp_features(image):

    radius = 3
    n_points = 8 * radius

    lbp = local_binary_pattern(
        image,
        n_points,
        radius,
        method="uniform"
    )

    histogram, _ = np.histogram(
        lbp.ravel(),
        bins=np.arange(0, n_points + 3),
        range=(0, n_points + 2),
        density=True
    )

    return histogram.reshape(1, -1)


# Prediction
def predict_defect(image, model):

    if image is None or image.size == 0:
        raise ValueError("Invalid image crop.")

    resized = cv2.resize(image, (128, 128))

    features = extract_lbp_features(resized)

    prediction = model.predict(features)[0]
    scores = model.decision_function(features)[0]

    return prediction, scores


# Sidebar
with st.sidebar:

    st.title("🔍 DefectLens")

    st.caption("Steel Surface Inspection")

    st.divider()

    st.markdown("**Model**")
    st.write("LBP + Support Vector Machine")

    st.markdown("**Supported Defects**")

    for defect in [
        "Crazing",
        "Inclusion",
        "Patches",
        "Pitted Surface",
        "Rolled-in Scale",
        "Scratches"
    ]:
        st.write(f"• {defect}")


# Main header
st.title("DefectLens")

st.caption(
    "Steel surface defect classification using Computer Vision and Machine Learning."
)

st.divider()


# Upload section
st.subheader("Image Inspection")

uploaded_file = st.file_uploader(
    "Upload a steel surface image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("L")
    image_array = np.array(image)

    height, width = image_array.shape

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("**Uploaded Image**")

        st.image(
            image_array,
            use_container_width=True
        )

        st.caption(f"Resolution: {width} × {height}")

    with col2:

        st.markdown("**Select Defect Region**")

        x1 = st.number_input(
            "Left (X1)",
            min_value=0,
            max_value=width - 1,
            value=0
        )

        y1 = st.number_input(
            "Top (Y1)",
            min_value=0,
            max_value=height - 1,
            value=0
        )

        x2 = st.number_input(
            "Right (X2)",
            min_value=1,
            max_value=width,
            value=width
        )

        y2 = st.number_input(
            "Bottom (Y2)",
            min_value=1,
            max_value=height,
            value=height
        )

    if x1 >= x2 or y1 >= y2:

        st.error("Please select valid crop coordinates.")

    else:

        cropped_image = image_array[
            int(y1):int(y2),
            int(x1):int(x2)
        ]

        st.markdown("**Selected Region**")

        st.image(cropped_image, width=250)

        if st.button(
            "Classify Defect",
            type="primary",
            use_container_width=True
        ):

            try:

                model = load_model()

                prediction, scores = predict_defect(
                    cropped_image,
                    model
                )

                st.session_state["prediction"] = prediction
                st.session_state["scores"] = scores
                st.session_state["classes"] = model.classes_

            except Exception as error:

                st.error(f"Prediction failed: {error}")

    # Results
    if "prediction" in st.session_state:

        st.divider()

        st.subheader("Prediction Results")

        prediction = st.session_state["prediction"]

        st.success(
            f"Predicted Defect: {prediction.replace('_', ' ').title()}"
        )

        score_df = pd.DataFrame({
            "Defect Class": st.session_state["classes"],
            "Decision Score": st.session_state["scores"]
        })

        score_df = score_df.sort_values(
            "Decision Score",
            ascending=False
        ).reset_index(drop=True)

        st.markdown("**Class-wise Decision Scores**")

        st.dataframe(
            score_df.round(4),
            use_container_width=True,
            hide_index=True
        )

        st.bar_chart(
            score_df.set_index("Defect Class"),
            horizontal=True
        )

        st.caption(
            "Decision scores are not calibrated probabilities."
        )

else:

    st.info("Upload an image to begin inspection.")


st.divider()

st.caption(
    "DefectLens | OpenCV · LBP · Scikit-learn · Streamlit"
)
