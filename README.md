# Biomechatronic Physiological Monitor

**Live demo:** [biomechatronic-monitor.streamlit.app](https://biomechatronic-monitor.streamlit.app)

**Full comparative writeup:** [ANALYSIS.md](ANALYSIS.md), a detailed comparison of the ECG and EEG pipelines, why performance differs between them, and what it demonstrates about signal specific feature engineering

An interactive application that applies two independently trained classifiers, one for ECG arrhythmia detection and one for EEG seizure detection, to example physiological signal segments. Built on top of two earlier signal processing and machine learning projects, this brings both into a single applied system with real-time prediction and explainability, rather than two separate offline scripts.

## What it does

- Select a signal type, ECG or EEG, from the sidebar
- Choose an example segment from a curated set spanning the full prediction confidence range, confident correct cases, misclassified cases, and borderline cases near the decision boundary
- View the raw waveform, the model's prediction, the true label, and a confidence score
- Expand "Why this prediction?" to see a SHAP based feature contribution chart, showing which specific features pushed the model toward its decision and by how much

## Methodology: honest, held out demonstration models

The models used in this app are deliberately different from the fully trained production models reported in the underlying project results. Each demo model was trained with its demonstrated patients excluded entirely from training, so predictions shown in the app reflect genuine performance on unseen patients rather than memorized training data. This was a deliberate fix during development, an earlier version used the full production model and appeared artificially perfect, since the demo patients had been part of its training set.

- ECG demo model: trained on 40 of 44 MIT-BIH patients, demonstrated on the remaining 4
- EEG demo model: trained on 445 of 495 patients, demonstrated on the remaining 50

## Curated examples

Rather than random sampling, demo examples are selected to include:

- Confidently correct predictions, both classes
- Misclassified examples, genuine model errors
- Borderline examples, prediction confidence near 50 percent

This mix is intentional for demonstration purposes and is not representative of overall model accuracy. Validated accuracy figures come from patient grouped cross validation on the full datasets, reported in the underlying project repositories, not from this curated demo set.

## Underlying projects

This app builds on two separate signal processing and machine learning projects:

- **ECG Arrhythmia Detection**: bandpass filtering, R peak detection, and physiologically motivated feature engineering (RR intervals, QRS width) on the MIT-BIH Arrhythmia Database, evaluated with patient grouped cross validation. [github.com/bansidani-cmd/ECG-arrhythmia-detection](https://github.com/bansidani-cmd/ECG-arrhythmia-detection)
- **EEG Seizure Detection**: time domain and frequency domain (FFT based band power) feature extraction on the Epileptic Seizure Recognition dataset, also evaluated with patient grouped cross validation.

## Tech stack

- Python, scikit-learn (Random Forest classifiers)
- SHAP, per prediction feature contribution explainability
- Streamlit, interactive web application and public deployment

## Running locally

```bash
pip install -r requirements.txt
streamlit run biomechatronic_monitor_app.py
```

Requires the six `.joblib` files included in this repository (two demo models, two demo example sets, two feature column lists).
