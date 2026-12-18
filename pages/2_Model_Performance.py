
import sys
sys.path.append("src")

import streamlit as st
import pandas as pd
import plotly.express as px

from evaluation import evaluate_model


st.set_page_config(
    page_title="Model Performance | DefectLens",
    page_icon="📊",
    layout="wide"
)

st.title("Model Performance")
st.caption("Validation results of the tuned LBP + SVM classifier.")

st.divider()


@st.cache_data
def get_evaluation():
    return evaluate_model()


try:

    results = get_evaluation()

    accuracy = results["accuracy"]
    precision = results["macro_precision"]
    recall = results["macro_recall"]
    f1 = results["macro_f1"]

    # Overall metrics
    st.subheader("Overall Performance")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Accuracy", f"{accuracy * 100:.2f}%")
    col2.metric("Precision", f"{precision * 100:.2f}%")
    col3.metric("Recall", f"{recall * 100:.2f}%")
    col4.metric("Macro F1", f"{f1 * 100:.2f}%")

    st.divider()

    # Class-wise performance
    st.subheader("Class-wise Performance")

    report = results["classification_report"]
    class_names = results["classes"]

    class_data = []

    for name in class_names:
        metrics = report[name]

        class_data.append({
            "Defect Class": name,
            "Precision": metrics["precision"],
            "Recall": metrics["recall"],
            "F1 Score": metrics["f1-score"],
            "Support": metrics["support"]
        })

    df = pd.DataFrame(class_data)

    st.dataframe(
        df.style.format({
            "Precision": "{:.3f}",
            "Recall": "{:.3f}",
            "F1 Score": "{:.3f}"
        }),
        use_container_width=True,
        hide_index=True
    )

    # Performance chart
    chart_data = df.melt(
        id_vars="Defect Class",
        value_vars=["Precision", "Recall", "F1 Score"],
        var_name="Metric",
        value_name="Score"
    )

    fig = px.bar(
        chart_data,
        x="Defect Class",
        y="Score",
        color="Metric",
        barmode="group",
        title="Performance by Defect Class",
        range_y=[0, 1]
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.divider()

    # Confusion matrix
    st.subheader("Confusion Matrix")

    cm = results["confusion_matrix"]
    labels = list(class_names)

    fig_cm = px.imshow(
        cm,
        x=labels,
        y=labels,
        text_auto=True,
        color_continuous_scale="Blues",
        labels={
            "x": "Predicted Class",
            "y": "Actual Class",
            "color": "Count"
        },
        aspect="auto"
    )

    fig_cm.update_layout(
        height=550,
        xaxis_side="bottom"
    )

    st.plotly_chart(
        fig_cm,
        use_container_width=True
    )

    st.caption(
        "Rows represent actual classes; columns represent predicted classes."
    )

    st.divider()

    # Evaluation details
    st.subheader("Evaluation Details")

    st.write("**Model:** Tuned Support Vector Machine")
    st.write("**Feature extraction:** Local Binary Patterns (LBP)")
    st.write("**Validation samples:**", len(results["y_true"]))

excepstet Exception as error:

    st.error(f"Could not load evaluation results: {error}")
