
import os
import json
import numpy as np
import pandas as pd
import joblib
import streamlit as st
import tensorflow as tf

ROOT = os.path.dirname(os.path.abspath(__file__))
ART = os.path.join(ROOT, "artifacts")

st.set_page_config(
    page_title="Diabetes Indicator Classification",
    page_icon="🩺",
    layout="wide"
)

@st.cache_resource
def load_artifacts():
    metadata_path = os.path.join(ART, "metadata.json")
    preprocessor_path = os.path.join(ART, "mlp_preprocessor.joblib")
    model_path = os.path.join(ART, "best_mlp.keras")

    for path in [metadata_path, preprocessor_path, model_path]:
        if not os.path.exists(path):
            raise FileNotFoundError(f"Required file not found: {path}")

    with open(metadata_path, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    preprocessor = joblib.load(preprocessor_path)
    model = tf.keras.models.load_model(model_path)

    features = metadata["feature_columns"]
    threshold = float(metadata.get("threshold", 0.5))

    return features, preprocessor, model, threshold


st.title("🩺 Diabetes Indicator Classification")
st.write(
    "Academic demonstration using CDC Diabetes Health Indicators."
)

st.warning(
    "This is an academic demonstration, not a medical diagnostic tool. "
    "Do not use its predictions for diagnosis or treatment decisions."
)

try:
    FEATURES, PREPROCESSOR, MODEL, THRESHOLD = load_artifacts()
    st.success("Model and preprocessing artifacts loaded successfully.")

except Exception as e:
    st.error("Unable to load the model or required files.")
    st.exception(e)
    st.stop()


st.subheader("Upload CSV Dataset")

st.write(
    f"Upload a CSV file containing all {len(FEATURES)} predictor columns."
)

uploaded_file = st.file_uploader(
    "Choose CSV file",
    type=["csv"]
)

if uploaded_file is not None:

    try:
        data = pd.read_csv(uploaded_file)

        if data.empty:
            st.error("Uploaded CSV contains no data rows.")
            st.stop()

        missing = [
            column for column in FEATURES
            if column not in data.columns
        ]

        if missing:
            st.error(
                "Missing required feature columns: "
                + ", ".join(missing)
            )
            st.stop()

        st.write("### Uploaded Dataset Preview")
        st.dataframe(data.head(), use_container_width=True)

        if st.button("Run Prediction", type="primary"):

            with st.spinner("Generating predictions..."):

                x_frame = data.loc[:, FEATURES].copy()

                for column in FEATURES:
                    x_frame[column] = pd.to_numeric(
                        x_frame[column],
                        errors="coerce"
                    )

                transformed = PREPROCESSOR.transform(x_frame)

                if hasattr(transformed, "toarray"):
                    transformed = transformed.toarray()

                transformed = np.asarray(
                    transformed,
                    dtype=np.float32
                )

                scores = MODEL.predict(
                    transformed,
                    verbose=0
                ).reshape(-1)

                labels = (scores >= THRESHOLD).astype(int)

                results = pd.DataFrame({
                    "Predicted Class": labels,
                    "Meaning": np.where(
                        labels == 1,
                        "Prediabetes or diabetes",
                        "No diabetes"
                    ),
                    "Class-1 Model Score": np.round(scores, 4)
                })

            st.success("Predictions generated successfully!")

            st.subheader("Prediction Results")
            st.dataframe(results, use_container_width=True)

            col1, col2 = st.columns(2)

            with col1:
                st.metric(
                    "Total Records",
                    len(results)
                )

            with col2:
                st.metric(
                    "Positive Predictions",
                    int((labels == 1).sum())
                )

            csv_output = results.to_csv(index=False).encode("utf-8")

            st.download_button(
                label="Download Predictions CSV",
                data=csv_output,
                file_name="diabetes_predictions.csv",
                mime="text/csv"
            )

    except Exception as e:
        st.error("Prediction failed. Please check your CSV and model files.")
        st.exception(e)


st.divider()

st.caption(
    "Class 0 = No diabetes | "
    "Class 1 = Prediabetes or diabetes. "
    "The original target combines both positive conditions."
)
