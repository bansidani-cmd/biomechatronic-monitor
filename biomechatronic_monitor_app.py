"""

BIOMECHATRONICS PROJECT - PHASE 2: Combined Physiological Monitor

An interactive application that applies the trained ECG arrhythmia
model and the trained EEG seizure model to example signal segments,
displaying the input waveform, the extracted features, and the
model's prediction alongside the true label.

This brings together the two separate classification pipelines built
in the ECG and EEG projects into one applied system, illustrating the
sensing-plus-decision-making structure central to biomechatronics.

REQUIREMENTS:
    pip install streamlit joblib numpy matplotlib

REQUIRED FILES (all in the same folder as this script):
    ecg_arrhythmia_model.joblib
    ecg_feature_columns.joblib
    ecg_demo_examples.joblib
    eeg_seizure_model.joblib
    eeg_feature_columns.joblib
    eeg_demo_examples.joblib

RUN WITH:
    streamlit run biomechatronic_monitor_app.py

"""

import streamlit as st
import joblib
import numpy as np
import matplotlib.pyplot as plt
import shap

st.set_page_config(page_title="Biomechatronic Physiological Monitor", layout="centered")

@st.cache_resource
def load_ecg_assets():
    model = joblib.load('ecg_demo_model.joblib')
    feature_names = joblib.load('ecg_feature_columns.joblib')
    examples = joblib.load('ecg_demo_examples.joblib')
    return model, feature_names, examples

@st.cache_resource
def load_eeg_assets():
    model = joblib.load('eeg_demo_model.joblib')
    feature_names = joblib.load('eeg_feature_columns.joblib')
    examples = joblib.load('eeg_demo_examples.joblib')
    return model, feature_names, examples

ecg_model, ecg_feature_names, ecg_examples = load_ecg_assets()
eeg_model, eeg_feature_names, eeg_examples = load_eeg_assets()

st.title("Biomechatronic Physiological Monitor")
st.write(
    "Applies two trained classifiers, one for ECG arrhythmia detection and "
    "one for EEG seizure detection, to example physiological signal segments. "
    "Both models were evaluated using patient-grouped cross-validation, and "
    "the models used here were trained with the demonstrated patients "
    "excluded, so predictions reflect genuine performance on unseen data."
)
st.caption(
    "Note: examples below are deliberately curated to include confident, "
    "borderline, and misclassified cases for demonstration purposes. "
    "The mix is not representative of overall accuracy. See the project "
    "README for validated cross-validation performance figures."
)

signal_type = st.sidebar.radio("Signal type", ["ECG", "EEG"])

if signal_type == "ECG":
    model = ecg_model
    feature_names = ecg_feature_names
    examples = ecg_examples
    class_names = ["Normal", "Abnormal"]
    unit_label = "Heartbeat waveform"
    x_label = "Sample (216 samples, ~600 ms)"
else:
    model = eeg_model
    feature_names = eeg_feature_names
    examples = eeg_examples
    class_names = ["Non-seizure", "Seizure"]
    unit_label = "EEG segment"
    x_label = "Sample (178 samples, 1 second)"

def categorize(example, model):
    proba = model.predict_proba(np.array(example['features']).reshape(1, -1))[0][1]
    pred = int(proba >= 0.5)
    if pred != example['true_label']:
        return "Misclassified"
    elif 0.35 <= proba <= 0.65:
        return "Borderline"
    else:
        return "Confident"

example_labels = [
    f"Example {i+1} (true: {class_names[ex['true_label']]}, {categorize(ex, model)})"
    for i, ex in enumerate(examples)
]
selected_idx = st.selectbox(f"Select a {signal_type} example", range(len(examples)), format_func=lambda i: example_labels[i])

example = examples[selected_idx]

fig, ax = plt.subplots(figsize=(8, 3))
ax.plot(example['waveform'], color='steelblue' if signal_type == 'ECG' else 'mediumpurple')
ax.set_title(f"{unit_label} - Example {selected_idx + 1}")
ax.set_xlabel(x_label)
ax.set_ylabel("Amplitude")
st.pyplot(fig)

features_array = np.array(example['features']).reshape(1, -1)
prediction = model.predict(features_array)[0]
probability = model.predict_proba(features_array)[0][1]

predicted_label = class_names[prediction]
true_label = class_names[example['true_label']]

col1, col2 = st.columns(2)
col1.metric("Model prediction", predicted_label)
col2.metric("True label", true_label)

st.write(f"Predicted probability of {class_names[1]}: {probability:.3f}")
st.progress(float(probability))

if prediction == example['true_label']:
    st.success("Prediction matches the true label.")
else:
    st.error("Prediction does not match the true label.")

with st.expander("View extracted features"):
    for name, value in zip(feature_names, example['features']):
        st.write(f"{name}: {value:.4f}")

with st.expander("Why this prediction? (feature contributions)"):
    @st.cache_resource
    def get_explainer(_model, model_key):
        return shap.TreeExplainer(_model)

    explainer = get_explainer(model, signal_type)
    shap_result = explainer.shap_values(features_array)

    # Different shap versions return slightly different shapes; this
    # handles both to reliably isolate contributions toward the positive
    # class (Abnormal / Seizure).
    if isinstance(shap_result, list):
        contributions = shap_result[1][0]
    elif shap_result.ndim == 3:
        contributions = shap_result[0, :, 1]
    else:
        contributions = shap_result[0]

    order = np.argsort(np.abs(contributions))[::-1]
    sorted_names = [feature_names[i] for i in order]
    sorted_contribs = contributions[order]
    colors = ['crimson' if c > 0 else 'steelblue' for c in sorted_contribs]

    fig2, ax2 = plt.subplots(figsize=(8, 4))
    ax2.barh(sorted_names[::-1], sorted_contribs[::-1], color=colors[::-1])
    ax2.set_xlabel(f"Contribution toward '{class_names[1]}'")
    ax2.set_title("Feature Contributions to This Prediction")
    ax2.axvline(0, color='black', linewidth=0.8)
    plt.tight_layout()
    st.pyplot(fig2)

    st.caption(
        f"Red bars push the prediction toward '{class_names[1]}', "
        f"blue bars push toward '{class_names[0]}'. Bar length reflects "
        f"the size of that feature's contribution to this specific prediction."
    )

    top_feature = sorted_names[0]
    top_direction = class_names[1] if sorted_contribs[0] > 0 else class_names[0]
    st.write(f"The most influential feature for this prediction was **{top_feature}**, pushing toward **{top_direction}**.")