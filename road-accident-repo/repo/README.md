# 🚦 Road Traffic Accident Severity Prediction — Addis Ababa

**Comparative and explainable machine learning under severe class imbalance**

![Python](https://img.shields.io/badge/Python-3.x-blue?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange?logo=scikitlearn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-Boosting-green)
![SHAP](https://img.shields.io/badge/SHAP-Explainability-purple)
![Colab](https://img.shields.io/badge/Open%20in-Colab-F9AB00?logo=googlecolab&logoColor=white)

This project predicts the **severity of road traffic accidents** (Slight, Serious, or Fatal injury) in Addis Ababa, Ethiopia, from information about the driver, the vehicle, the road and the environmental conditions. Because fatal accidents make up only about **1%** of the data, the main focus is on **how different class-imbalance strategies affect each model**, and on **explaining** the best model's predictions with SHAP.

---

## 📌 Table of Contents
- [Overview](#-overview)
- [Dataset](#-dataset)
- [Methodology](#-methodology)
- [Results](#-results)
- [Explainability (SHAP)](#-explainability-shap)
- [Project Structure](#-project-structure)
- [How to Run](#-how-to-run)
- [Limitations & Future Work](#-limitations--future-work)

---

## 🔍 Overview

Three classifiers are compared under the same three settings, giving **9 experiments** in total:

| | No treatment | SMOTENC | Class weighting |
|---|:---:|:---:|:---:|
| **Logistic Regression** | ✅ | ✅ | ✅ |
| **Random Forest** | ✅ | ✅ | ✅ |
| **XGBoost** | ✅ | ✅ | ✅ (via `sample_weight`) |

All models are trained on the same stratified training split and evaluated on the same held-out test split.

---

## 📊 Dataset

- **Source:** Road Traffic Accident (RTA) dataset collected in Addis Ababa, Ethiopia
- **Size:** 8,210 records × 33 columns
- **Target:** `Accident_severity`

| Class | Count | Share |
|---|---:|---:|
| Slight Injury | 7,082 | 86.26% |
| Serious Injury | 1,046 | 12.74% |
| Fatal injury | 82 | **1.00%** |

![Class distribution](images/eda_class_distribution.png)

> ⚠️ The dataset file (`train.csv`) is not included in this repository. Place it in the project's root folder before running the notebook.

---

## 🧪 Methodology

### 1. Feature selection
17 features were selected (15 categorical, 2 numerical):

`Hour` (extracted from `Time`), `Day_of_week`, `Age_band_of_driver`, `Sex_of_driver`, `Type_of_vehicle`, `Area_accident_occured`, `Lanes_or_Medians`, `Road_allignment`, `Types_of_Junction`, `Road_surface_type`, `Road_surface_conditions`, `Light_conditions`, `Weather_conditions`, `Type_of_collision`, `Number_of_vehicles_involved`, `Vehicle_movement`, `Pedestrian_movement`

### 2. Preprocessing pipeline
- **Imputation:** most frequent value for categorical features, median for numerical features
- **Encoding:** One-Hot Encoding for categorical features
- **Scaling:** `StandardScaler` for numerical features (Logistic Regression only)
- **Split:** stratified 80/20 train/test split (`random_state=42`)

All preprocessing and resampling steps live **inside an `imblearn` Pipeline**, so SMOTENC is applied only to the training data and there is **no data leakage**.

### 3. Imbalance handling
- **SMOTENC:** synthetic oversampling that handles mixed categorical and numerical features
- **Class weighting:** `class_weight='balanced'` for LR and RF; balanced per-row `sample_weight` for XGBoost (its multiclass equivalent)

### 4. Evaluation metrics
Accuracy is misleading here (predicting "Slight Injury" for everything gives ~86%), so the **primary metric is Macro F1**, supported by **Balanced Accuracy** and **per-class Recall**.

---

## 🏆 Results

| Model | Accuracy | Macro F1 | Balanced Acc | Recall (Fatal) | Recall (Serious) | Recall (Slight) |
|---|---:|---:|---:|---:|---:|---:|
| **XGBoost + Class Weight** 🥇 | 0.714 | **0.423** | **0.515** | 0.353 | **0.431** | 0.761 |
| Random Forest + SMOTENC | 0.814 | 0.377 | 0.370 | 0.059 | 0.124 | 0.925 |
| XGBoost + SMOTENC | 0.769 | 0.353 | 0.359 | 0.059 | 0.148 | 0.869 |
| XGBoost | 0.864 | 0.333 | 0.345 | 0.000 | 0.038 | 0.996 |
| Logistic Regression + SMOTENC | 0.608 | 0.323 | 0.383 | 0.235 | 0.249 | 0.665 |
| Random Forest + Class Weight | 0.862 | 0.321 | 0.339 | 0.000 | 0.019 | 0.997 |
| Random Forest | 0.862 | 0.321 | 0.339 | 0.000 | 0.019 | 0.997 |
| Logistic Regression + Class Weight | 0.500 | 0.316 | 0.469 | **0.471** | 0.426 | 0.511 |
| Logistic Regression | 0.862 | 0.309 | 0.333 | 0.000 | 0.000 | 1.000 |

### Key findings
- **XGBoost + Class Weight** is the best configuration overall, with the highest Macro F1 (0.423) and Balanced Accuracy (0.515).
- Models **without imbalance treatment** reach ~86% accuracy but almost never detect Fatal or Serious accidents, which shows why accuracy alone is misleading.
- **Logistic Regression + Class Weight** achieves the highest Fatal recall (0.471), but at the cost of many false alarms on the majority class.
- For Random Forest, `class_weight='balanced'` had practically no effect, while SMOTENC improved its Macro F1.

![Confusion matrices](images/confusion_matrices.png)

---

## 🧠 Explainability (SHAP)

The best model (**XGBoost + Class Weight**) was explained with a model-agnostic **SHAP PermutationExplainer** applied to the full pipeline, so importances are reported on the **original features** rather than one-hot encoded columns. A custom masker was used so that mixed categorical/numerical inputs are supported.

**Top 5 most influential features:**
1. `Number_of_vehicles_involved`
2. `Hour`
3. `Age_band_of_driver`
4. `Day_of_week`
5. `Types_of_Junction`

![Overall SHAP importance](images/shap_overall.png)

<details>
<summary><b>Per-class SHAP importance</b> (click to expand)</summary>

| Fatal injury | Serious Injury | Slight Injury |
|:---:|:---:|:---:|
| ![](images/shap_fatal.png) | ![](images/shap_serious.png) | ![](images/shap_slight.png) |

</details>

---

## 📁 Project Structure

```
├── Road_Traffic_Accident_Modeling.ipynb   # Main notebook
├── requirements.txt                       # Python dependencies
├── images/                                # Figures used in this README
└── README.md
```

---

## 🚀 How to Run

### Option 1: Google Colab
Open the notebook in Colab and run all cells. If `train.csv` isn't found, the notebook will ask you to upload it.

### Option 2: Locally
```bash
git clone https://github.com/<rawaneldefrawy>/<road-accident-severity-prediction>.git
cd <road-accident-severity-prediction>
pip install -r requirements.txt
# put train.csv in this folder
jupyter notebook Road_Traffic_Accident_Modeling.ipynb
```

---

## ⚠️ Limitations & Future Work
- The Fatal class has only **17 samples** in the test set, so its metrics have high variance.
- No hyperparameter tuning was performed; tuning (e.g., with stratified cross-validation) could improve results.
- Decision-threshold tuning could further trade off recall between minority and majority classes.
- SHAP values were computed on a sample of 100 test observations to keep runtime reasonable.

---

## 🛠️ Tech Stack
`Python` · `pandas` · `NumPy` · `scikit-learn` · `imbalanced-learn` · `XGBoost` · `SHAP` · `Matplotlib` · `Seaborn`
