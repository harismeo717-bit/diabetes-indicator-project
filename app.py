import os
import json
import numpy as np
import pandas as pd
import joblib
import gradio as gr
import tensorflow as tf

ROOT = os.path.dirname(os.path.abspath(__file__))
ART = os.path.join(ROOT, "artifacts")

with open(os.path.join(ART, "metadata.json"), "r", encoding="utf-8") as f:
    META = json.load(f)

FEATURES = META["feature_columns"]
PREPROCESSOR = joblib.load(os.path.join(ART, "mlp_preprocessor.joblib"))
MODEL = tf.keras.models.load_model(os.path.join(ART, "best_mlp.keras"))
THRESHOLD = float(META.get("threshold", 0.5))

def predict_csv(file_path):
    if file_path is None:
        raise gr.Error("Please upload a CSV file.")
    data = pd.read_csv(file_path)
    if data.empty:
        raise gr.Error("The uploaded CSV has no data rows.")
    missing = [column for column in FEATURES if column not in data.columns]
    if missing:
        raise gr.Error("Required feature columns are missing: " + ", ".join(missing))
    x_frame = data.loc[:, FEATURES].copy()
    for column in FEATURES:
        x_frame[column] = pd.to_numeric(x_frame[column], errors="coerce")
    transformed = PREPROCESSOR.transform(x_frame)
    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()
    transformed = np.asarray(transformed, dtype=np.float32)
    scores = MODEL.predict(transformed, verbose=0).reshape(-1)
    labels = (scores >= THRESHOLD).astype(int)
    return pd.DataFrame({
        "Predicted class": labels,
        "Meaning": np.where(labels == 1, "Prediabetes or diabetes", "No diabetes"),
        "Class-1 model score": np.round(scores, 4)
    })

with gr.Blocks(title="Diabetes Indicator Classification — Academic Demo") as demo:
    gr.Markdown(
        "# Diabetes Indicator Classification\\n"
        "Academic demonstration using CDC survey indicators.\\n\\n"
        "**Not a medical diagnostic tool.** Do not use this output for diagnosis or treatment decisions."
    )
    csv_input = gr.File(
        label="Upload a CSV containing the 21 predictor columns",
        file_types=[".csv"],
        type="filepath"
    )
    run_button = gr.Button("Run prediction", variant="primary")
    predictions = gr.Dataframe(label="Predictions", interactive=False)
    run_button.click(fn=predict_csv, inputs=csv_input, outputs=predictions)
    gr.Markdown(
        "Class 0 = no diabetes; class 1 = prediabetes or diabetes. "
        "The target combines both positive conditions."
    )

if __name__ == "__main__":
    demo.launch()