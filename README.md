[README (2).md](https://github.com/user-attachments/files/28951502/README.2.md)
# Predictive Maintenance System for Industrial Equipment

A three-module machine learning system for industrial equipment health monitoring,
combining failure prediction, failure type diagnosis, and remaining useful life
estimation — built on realistic sensor data from the AI4I 2020 dataset.

Feature engineering is grounded in mechanical and thermodynamic principles:
power, thermal stress, mechanical stress, and wear-speed interactions derived
from first principles, not arbitrary transformations.

---

## Problem Statement

Unplanned equipment failures in manufacturing cause significant downtime and
financial loss. This project addresses three questions that maintenance engineers
ask in practice:

1. Will this machine fail? (binary classification)
2. What type of failure is occurring? (multi-class classification)
3. How much operating time remains before failure? (regression)

---

## Dataset

- **Source:** AI4I 2020 Predictive Maintenance Dataset — UCI Machine Learning Repository
- **Link:** https://www.kaggle.com/datasets/stephanmatzka/predictive-maintenance-dataset-ai4i-2020
- **Size:** 10,000 machine operation records
- **Sensor features:** Air temperature, process temperature, rotational speed, torque, tool wear
- **Failure types:** Tool Wear Failure (TWF), Heat Dissipation Failure (HDF), Power Failure (PWF), Overstrain Failure (OSF), Random Failure (RNF)
- **Class imbalance:** ~3.4% failure rate — handled with scale_pos_weight and class_weight='balanced'

---

## Feature Engineering

Five physics-derived features were created and validated through visual signal
analysis (boxplot separation between failure and non-failure classes) before
inclusion in the model:

| Feature | Formula | Physical Meaning |
|---|---|---|
| `thermal_stress` | Process temp - Air temp | Cooling margin — low values indicate heat dissipation risk |
| `mechanical_stress` | Torque × Rotational speed | Total mechanical load on the machine |
| `wear_speed_ratio` | Tool wear / (RPM + 1) | Abnormal wear rate relative to operating speed |
| `temp_torque` | Process temp × Torque | Combined thermal and mechanical stress |
| `overstrain_indicator` | Torque × Tool wear | Worn tool under high torque — primary overstrain signal |

Each feature was evaluated independently using boxplot separation analysis.
Features showing no meaningful separation between failure classes were dropped
before model training.

Machine type (L / M / H) was ordinally encoded as 0 / 1 / 2, reflecting the
true quality ordering, and treated as a numerical feature.

---

## System Architecture

```
Module 1: Failure Prediction      Binary classifier    Will this machine fail?
Module 2: Failure Type Diagnosis  Multi-class XGBoost  What type of failure?
Module 3: Remaining Useful Life   Regression           How many minutes remain?
```

---

## Module 1: Failure Prediction

**Task:** Binary classification — predict machine failure before it occurs.

**Handling class imbalance:** XGBoost `scale_pos_weight` set to ratio of
negative to positive samples (~28.4). Logistic Regression and Random Forest
trained with `class_weight='balanced'`.

**Evaluation:** Stratified 5-Fold Cross-Validation, ROC-AUC and PR-AUC
(Precision-Recall AUC is the primary metric given severe class imbalance).

| Model | ROC-AUC | Notes |
|---|---|---|
| Logistic Regression | — | Baseline |
| Random Forest | — | class_weight=balanced |
| Gradient Boosting | — | — |
| XGBoost | — | scale_pos_weight=28.4 |

*Fill in your cross-validation results above before publishing.*

---

## Module 2: Failure Type Diagnosis

**Task:** Multi-class classification — given a failure occurred, identify its type.

**Setup:** Trained only on failure records (Machine failure = 1). Random Failures
removed due to insufficient samples (< 20). Four failure types retained:
Heat Dissipation Failure, Overstrain Failure, Power Failure, Tool Wear Failure.

**Model:** XGBoost with `objective='multi:softprob'`

**Results on held-out test set:**

| Failure Type | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Heat Dissipation Failure | 0.92 | 1.00 | 0.96 | 23 |
| Overstrain Failure | 0.93 | 0.81 | 0.87 | 16 |
| Power Failure | 0.95 | 1.00 | 0.97 | 18 |
| Tool Wear Failure | 0.88 | 0.78 | 0.82 | 9 |
| **Overall accuracy** | | | **0.92** | **66** |
| Macro average | 0.92 | 0.90 | 0.91 | 66 |
| Weighted average | 0.92 | 0.92 | 0.92 | 66 |

The model correctly identifies failure type in 92% of cases. Tool Wear Failure
has the lowest recall (0.78) due to limited training samples (9 test cases).

---

## Module 3: Remaining Useful Life Estimation

**Task:** Regression — estimate remaining operating time before failure.

**RUL proxy construction:** For non-failure records, RUL = max tool wear in
dataset minus current tool wear. For failure records, RUL = 0.

**Results:**

| Model | MAE (min) | R² |
|---|---|---|
| Gradient Boosting | 0.3 | 1.0000 |
| Random Forest | 0.0 | 1.0000 |
| XGBoost | 0.0 | 1.0000 |

Note: R²=1.0 reflects that the RUL proxy is directly derived from tool wear,
which is present as a raw feature. In a real deployment scenario, RUL would be
estimated from historical machine sequences without direct access to the wear
accumulation target, which would produce more realistic and lower scores.
This module demonstrates the regression pipeline structure — the proxy target
is a known limitation acknowledged in the methodology.

---

## Technologies Used

- Python 3.12
- pandas, NumPy
- scikit-learn (Pipeline, StandardScaler, StratifiedKFold)
- XGBoost (XGBClassifier, XGBRegressor)
- Matplotlib, Seaborn
- joblib

---

## How to Run

Clone the repository:

```bash
git clone https://github.com/Guirat-Ayoub/predictive-maintenance-system.git
cd predictive-maintenance-system
pip install -r requirements.txt
```

Open the notebook in Google Colab:

https://colab.research.google.com/github/Guirat-Ayoub/predictive-maintenance-system/blob/main/Predictive_Maintenance_System_for_Industrial_Equipment.ipynb

The full dataset is available at:
https://www.kaggle.com/datasets/stephanmatzka/predictive-maintenance-dataset-ai4i-2020

---

## Key Findings

- Overstrain failures show the strongest separation in the `overstrain_indicator`
  feature (torque × tool wear), confirming the physical mechanism
- Heat Dissipation Failures are the most accurately diagnosed failure type (F1=0.96),
  consistent with the strong signal in `thermal_stress`
- Tool Wear Failures have the lowest recall (0.78) — limited training samples
  and the stochastic nature of tool wear make this the hardest class to diagnose
- The RUL proxy target (derived from tool wear maximum) produces near-perfect
  regression scores, which reflects the proxy construction rather than true
  predictive power — a real RUL system requires sequential machine lifetime data

---

## Limitations and Future Work

- The RUL proxy is a simplification — real RUL requires longitudinal machine
  lifetime sequences (e.g. NASA CMAPSS dataset), not cross-sectional records
- Random Failures (RNF) were excluded from diagnosis due to insufficient samples
- A Streamlit maintenance dashboard is planned as the next development step
- SHAP explainability per failure type would improve actionability for engineers
