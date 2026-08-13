# Comparative Analysis: ECG Arrhythmia Detection vs EEG Seizure Detection

This document compares two independently built physiological signal classification pipelines, applied to cardiac and neural signals respectively, and draws out what the differences reveal about signal processing and evaluation methodology more broadly.

## Overview

Both projects follow the same core structure: load raw physiological signal data, engineer domain informed features, evaluate using patient grouped cross validation to prevent data leakage, and report precision, recall, and ROC/PR curves rather than accuracy alone. Applying one consistent methodology to two different signal types, rather than just building two unrelated models, is what makes the comparison meaningful.

| | ECG Arrhythmia Detection | EEG Seizure Detection |
|---|---|---|
| Dataset | MIT-BIH Arrhythmia Database | Epileptic Seizure Recognition (Bonn/UCI) |
| Signal | Single lead cardiac electrical activity | Single channel intracranial EEG |
| Task | Classify individual heartbeats, normal vs abnormal | Classify 1 second segments, seizure vs non-seizure |
| Scale | 44 patients, 103,636 beats | 495 patients, 11,500 segments |
| Evaluation | 5 fold patient grouped cross validation | 5 fold patient grouped cross validation |
| F1 (positive class) | 0.730 ± 0.080 | 0.949 ± 0.021 |
| ROC AUC | 0.918 | 0.996 |

## Why feature engineering looked different for each signal

ECG has a clear, repeating landmark, the R peak, so features center on the timing and shape of that one recurring event: time since the previous beat, time until the next beat, the beat's amplitude and energy, and an estimate of QRS complex width motivated by the physiology of ventricular origin abnormal beats.

EEG has no single recurring landmark. Brain activity is better described in terms of oscillation frequency, so features instead center on the frequency domain: power within each standard EEG band (delta through gamma), computed via the Fast Fourier Transform, alongside simple time domain statistics like variance and peak to peak amplitude.

This reflects a broader principle in biosignal processing: feature engineering should follow the underlying physiology of the signal, not a fixed template applied blindly across signal types.

## Why EEG classification performed substantially better

The gap between the two results, F1 of 0.949 versus 0.730, is not a sign that one pipeline was built better than the other. It reflects a genuine difference in task difficulty.

The EEG dataset used here comes from intracranial electrodes placed directly over the seizure focus during clinical monitoring, an intentionally clean, high contrast benchmark where seizure segments differ dramatically in both amplitude and rhythmicity from baseline activity. Published research on this dataset commonly reports accuracy in the 95 to 99 percent range, consistent with what was found here.

Arrhythmia presentation in ECG is subtler and more heterogeneous. Different abnormal beat types (premature ventricular contractions, atrial fibrillation, and others) present with different timing and shape signatures, and that variation differs meaningfully from patient to patient. Cross validation on the full 44 patient MIT-BIH pool showed individual fold F1 scores ranging from 0.617 to 0.862, confirming that performance depends heavily on which patients happen to be in the test set, a direct consequence of this heterogeneity.

## A visible difference in model confidence

Applying both trained models to individual examples in the companion interactive application surfaces this difficulty gap directly. EEG predictions are almost always confident, probabilities near 0.000 or 1.000, reflecting the near total class separation implied by a 0.996 ROC AUC. ECG predictions span the full probability range, including many genuinely uncertain cases, reflecting a harder problem where the model has real reason to hedge.

This is a useful general lesson: a single accuracy or F1 number describes average performance, but the distribution of prediction confidence describes how separable the underlying classes actually are. Two models with similar reported metrics can behave very differently at the level of individual predictions.

## The deep learning comparison

A 1D convolutional neural network trained directly on raw ECG beat waveforms was benchmarked against the hand crafted feature approach. The CNN did not outperform the Random Forest on engineered features, and investigating why surfaced a genuine finding, a gap between validation accuracy on held out beats from training patients and true test accuracy on entirely unseen patients, indicating the network partly learned patient specific waveform characteristics that did not generalize. A targeted fix (correcting an amplitude normalization choice that was erasing real signal) improved recall but not overall F1, suggesting the underperformance reflected a genuine data and architecture limitation rather than a simple preprocessing bug.

This experiment was not repeated for EEG. Given the EEG task's near complete class separability under the existing feature based approach, a raw waveform deep learning model would likely match or only marginally exceed the current result, without revealing a comparably interesting generalization story. Where to invest additional modeling effort is itself a judgment call informed by how much headroom a simpler approach leaves.

## What this demonstrates

Taken together, these two projects demonstrate a consistent set of principles applied across genuinely different signal types and difficulty levels: physiology informed feature engineering, patient level evaluation to avoid inflated results, honest reporting of cross validation variance rather than a single favorable split, and a willingness to test whether added model complexity is actually justified by the data rather than assumed. The combined interactive application makes both models directly inspectable, including per prediction explainability, rather than leaving the results as static offline reports.

## Project links

- [ECG Arrhythmia Detection repository](https://github.com/bansidani-cmd/ECG-arrhythmia-detection)
- [EEG Seizure Detection repository](https://github.com/bansidani-cmd/EEG-seizure-detection)
- [Live combined application](https://biomechatronic-monitor.streamlit.app)
