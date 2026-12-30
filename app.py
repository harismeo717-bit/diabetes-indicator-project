
import os
import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf

ROOT = os.path.dirname(os.path.abspath(__file__))
ART = ROOT

st.set_page_config(
    page_title="DiabetesAI | Indicator Classification",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded"
)

# -------------------- CUSTOM DESIGN --------------------

st.markdown("""
<style>
    .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
        max-width: 1250px;
    }
    .hero {
        padding: 28px;
        border-radius: 16px;
        background: linear-gradient(120deg,#142D4E,#245B73);
        color: white;
        margin-bottom: 22px;
    }
    .hero h1 { color: white; margin-bottom: 8px; }
    .hero p { color: #D5E7EF; }
    div[data-testid="stMetric"] {
        background: rgba(128,128,128,0.08);
        padding: 16px;
        border-radius: 12px;
        border: 1px solid rgba(128,128,128,0.2);
    }
    .notice {
        padding: 14px;
        border-radius: 10px;
        background: rgba(220,170,30,0.12);
        border: 1px solid rgba(220,170,30,0.4);
        margin: 12px 0;
    }
</style>
""", unsafe_allow_html=True)


# -------------------- LOAD MODEL --------------------

@st.cache_resource
def load_artifacts():
    with open(os.path.join(ART, "metadata.json"), "r",
              encoding="utf-8") as f:
        metadata = json.load(f)

    features = metadata["feature_columns"]

    preprocessor = joblib.load(
        os.path.join(ART, "mlp_preprocessor.joblib")
    )

    model = tf.keras.models.load_model(
        os.path.join(ART, "best_mlp.keras")
    )

    threshold = float(metadata.get("threshold", 0.5))

    return metadata, features, preprocessor, model, threshold


try:
    META, FEATURES, PREPROCESSOR, MODEL, THRESHOLD = load_artifacts()
    model_ready = True
except Exception as e:
    st.error("Model loading failed.")
    st.exception(e)
    st.stop()


# -------------------- PREDICTION FUNCTION --------------------

def predict_records(data):
    missing = [c for c in FEATURES if c not in data.columns]

    if missing:
        raise ValueError(
            "Missing required columns: " + ", ".join(missing)
        )

    frame = data.loc[:, FEATURES].copy()

    for column in FEATURES:
        frame[column] = pd.to_numeric(
            frame[column], errors="coerce"
        )

    if frame.isna().any().any():
        raise ValueError(
            "Input contains missing or non-numeric feature values. "
            "Please correct the CSV or input values."
        )

    transformed = PREPROCESSOR.transform(frame)

    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()

    transformed = np.asarray(transformed, dtype=np.float32)

    scores = MODEL.predict(transformed, verbose=0).reshape(-1)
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

    return results


# -------------------- SIDEBAR --------------------

with st.sidebar:
    st.markdown("## 🩺 DiabetesAI")
    st.caption("Academic AI Classification System")
    st.divider()

    page = st.radio(
        "NAVIGATION",
        [
            "Dashboard",
            "Manual Prediction",
            "CSV Prediction",
            "Analytics",
            "About Project"
        ]
    )

    st.divider()
    st.success("AI model loaded")
    st.caption("TensorFlow MLP Classifier")
    st.caption("CDC Diabetes Health Indicators")


# -------------------- HEADER --------------------

st.markdown("""
<div class="hero">
    <h1>Diabetes Indicator Classification</h1>
    <p>AI-powered academic classification using health,
    lifestyle and demographic indicators.</p>
</div>
""", unsafe_allow_html=True)

st.markdown("""
<div class="notice">
<b>Academic use only:</b> This model is not a medical diagnostic
tool. Its predictions must not be used for diagnosis or treatment.
</div>
""", unsafe_allow_html=True)


# -------------------- DASHBOARD --------------------

if page == "Dashboard":

    st.subheader("Dashboard Overview")
    st.write("Welcome to the Diabetes Indicator Classification System.")

    c1, c2, c3 = st.columns(3)

    with c1:
        st.metric("Input Features", len(FEATURES))

    with c2:
        st.metric("Classification Classes", 2)

    with c3:
        st.metric("Model Type", "MLP Neural Network")

    st.divider()

    left, right = st.columns(2)

    with left:
        st.subheader("Prediction Modules")
        st.write("""
        - Manual indicator-based prediction
        - CSV batch prediction
        - Prediction score display
        - Downloadable prediction results
        - Classification analytics
        """)

    with right:
        st.subheader("Classification")
        st.info("Class 0: No diabetes")
        st.warning("Class 1: Prediabetes or diabetes")

    st.divider()
    st.subheader("Model Information")

    st.write("**Project:**", META.get("project", "Diabetes Classification"))
    st.write("**Dataset:**", META.get("dataset", "CDC Diabetes Health Indicators"))
    st.write("**Target:**", META.get("target", "Diabetes_binary"))
    st.write("**Threshold:**", THRESHOLD)


# -------------------- MANUAL PREDICTION --------------------

elif page == "Manual Prediction":

    st.subheader("Manual Indicator Input")
    st.write("Enter the 21 dataset indicators to run an academic model prediction.")

    st.info(
        "Use the original CDC dataset coding. "
        "This form is for demonstrating model functionality, not medical assessment."
    )

    binary_features = [
        "HighBP", "HighChol", "CholCheck", "Smoker", "Stroke",
        "HeartDiseaseorAttack", "PhysActivity", "Fruits",
        "Veggies", "HvyAlcoholConsump", "AnyHealthcare",
        "NoDocbcCost", "DiffWalk", "Sex"
    ]

    specs = {
        "BMI": (12.0, 98.0, 25.0, 0.1),
        "GenHlth": (1, 5, 3, 1),
        "MentHlth": (0, 30, 0, 1),
        "PhysHlth": (0, 30, 0, 1),
        "Age": (1, 13, 8, 1),
        "Education": (1, 6, 4, 1),
        "Income": (1, 8, 5, 1)
    }

    with st.form("manual_prediction_form"):

        st.markdown("#### Lifestyle and health indicators")

        values = {}

        columns = st.columns(3)

        for i, feature in enumerate(FEATURES):
            with columns[i % 3]:

                if feature in binary_features:
                    values[feature] = st.selectbox(
                        feature,
                        options=[0, 1],
                        format_func=lambda x: (
                            "0 — No" if x == 0 else "1 — Yes"
                        ),
                        key=f"manual_{feature}"
                    )

                elif feature in specs:
                    low, high, default, step = specs[feature]

                    values[feature] = st.number_input(
                        feature,
                        min_value=low,
                        max_value=high,
                        value=default,
                        step=step,
                        key=f"manual_{feature}"
                    )

                else:
                    st.warning(f"Unknown feature: {feature}")

        submitted = st.form_submit_button(
            "Generate Prediction",
            type="primary",
            use_container_width=True
        )

    if submitted:
        try:
            input_df = pd.DataFrame(
                [[values[f] for f in FEATURES]],
                columns=FEATURES
            )

            result = predict_records(input_df)
            label = int(result.iloc[0]["Predicted Class"])
            score = float(result.iloc[0]["Class-1 Model Score"])

            st.divider()
            st.subheader("Prediction Result")

            a, b = st.columns(2)

            with a:
                st.metric("Predicted Class", label)

            with b:
                st.metric("Class-1 Model Score", f"{score:.4f}")

            if label == 1:
                st.warning("Class 1: Prediabetes or diabetes")
            else:
                st.success("Class 0: No diabetes")

            st.caption(
                "Model output score is not a clinical probability."
            )

            st.dataframe(result, use_container_width=True)

            st.download_button(
                "Download Result",
                result.to_csv(index=False).encode("utf-8"),
                file_name="manual_prediction.csv",
                mime="text/csv"
            )

        except Exception as e:
            st.error(f"Prediction error: {e}")


# -------------------- CSV PREDICTION --------------------

elif page == "CSV Prediction":

    st.subheader("Batch CSV Prediction")
    st.write("Upload a CSV containing all 21 predictor columns.")

    uploaded = st.file_uploader(
        "Choose your CSV file",
        type=["csv"],
        key="batch_csv"
    )

    if uploaded is not None:

        try:
            data = pd.read_csv(uploaded)

            st.success(f"CSV loaded: {len(data):,} records")
            st.write("Dataset preview")
            st.dataframe(data.head(10), use_container_width=True)

            missing = [f for f in FEATURES if f not in data.columns]

            if missing:
                st.error("Missing columns: " + ", ".join(missing))

            else:
                if st.button("Run Batch Prediction", type="primary"):

                    with st.spinner("Running the trained MLP model..."):
                        results = predict_records(data)

                    st.session_state["batch_results"] = results

                    st.success("Predictions generated successfully!")

        except Exception as e:
            st.error(f"Unable to read CSV: {e}")

    if "batch_results" in st.session_state:
        results = st.session_state["batch_results"]

        st.subheader("Prediction Results")
        st.dataframe(results, use_container_width=True)

        total = len(results)
        positive = int((results["Predicted Class"] == 1).sum())
        negative = total - positive

        a, b, c = st.columns(3)

        a.metric("Total Records", total)
        b.metric("Class 0", negative)
        c.metric("Class 1", positive)

        st.download_button(
            "Download Prediction Report",
            results.to_csv(index=False).encode("utf-8"),
            file_name="diabetes_prediction_report.csv",
            mime="text/csv"
        )


# -------------------- ANALYTICS --------------------

elif page == "Analytics":

    st.subheader("Prediction Analytics")

    if "batch_results" not in st.session_state:
        st.info("Run a CSV prediction first to view analytics.")
    else:
        results = st.session_state["batch_results"]

        counts = results["Meaning"].value_counts()

        total = len(results)
        positive = int(
            (results["Predicted Class"] == 1).sum()
        )
        negative = total - positive

        a, b, c = st.columns(3)

        a.metric("Total Records", total)
        b.metric("No diabetes", negative)
        c.metric("Positive class", positive)

        st.subheader("Class Distribution")
        st.bar_chart(counts)

        st.subheader("Model Score Distribution")
        st.bar_chart(results["Class-1 Model Score"])


# -------------------- ABOUT --------------------

elif page == "About Project":

    st.subheader("About This Project")

    st.write("""
    This project demonstrates binary classification using the
    CDC Diabetes Health Indicators dataset.

    The original target has been converted into two classes:
    - Class 0: No diabetes
    - Class 1: Prediabetes or diabetes

    The deployed application uses a saved preprocessing pipeline
    and a trained TensorFlow Multi-Layer Perceptron model.
    """)

    st.subheader("Project Details")

    st.write("**Dataset:**", META.get("dataset"))
    st.write("**Target:**", META.get("target"))
    st.write("**Model:** TensorFlow MLP")
    st.write("**Input Features:**", len(FEATURES))

    st.subheader("Feature Names")

    st.dataframe(
        pd.DataFrame({"Input Features": FEATURES}),
        use_container_width=True
    )

    st.divider()

    st.caption(
        "Research and educational demonstration only. "
        "Not intended for clinical use."
    )


# -------------------- FOOTER --------------------

st.divider()

st.caption(
    "DiabetesAI | Academic AI Semester Project | "
    "CDC Diabetes Health Indicators | Not a medical diagnostic tool"
)
