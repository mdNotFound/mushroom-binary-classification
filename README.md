# Mushroom Binary Classification

A machine learning pipeline that classifies mushrooms as **edible (e)** or **poisonous (p)** based on their physical characteristics. Built for the `mlp-jan-2026-kaggle-assignment-2` Kaggle competition.

## Overview

The notebook walks through a full ML workflow: EDA, missing value handling, outlier analysis, feature encoding, and comparison of eight classification algorithms, followed by hyperparameter tuning and generation of a submission file.

## Dataset

- **Source:** `mlp-jan-2026-kaggle-assignment-2` Kaggle competition (`train.csv`, `test.csv`)
- **Shape:** 26 columns — 22 categorical (object), 3 integer, 1 float
- **Target:** `class` (`e` = edible, `p` = poisonous)
- **Features:** cap shape/color, gill color, stalk root, ring number/type, number of bruises, and other physical traits

## Exploratory Data Analysis

- Checked dtypes and summary statistics; data skewed toward the lower end of most numeric ranges
- Found missing values in `odor`, `stalk-root`, `ring-number`, and `ring-type`
- Noticed `ring-number` and `ring-type` had an identical count of missing values, suggesting those mushrooms simply lack rings
- No duplicate rows
- IQR-based outlier check flagged 564 outliers in `ring-number`, judged not to be true outliers since some mushrooms biologically have 2 rings
- Class distribution roughly balanced (slightly more edible than poisonous), so no resampling needed
- `gill-color` visually stood out as a likely important feature (e.g., black/red skew edible, buff skews poisonous)

## Preprocessing

1. **Missing values:**
   - `stalk-root` imputed with the most frequent value (categorical)
   - `odor` column dropped
   - Rows missing `ring-number` dropped (small number, no ring present)
2. **Encoding:**
   - Target `class` encoded with `LabelEncoder` (no ordinal relationship between `e`/`p`)
   - Categorical features one-hot encoded, numeric features standardized, via a single `ColumnTransformer`
3. **Split:** 80/20 train-test split (`random_state=42`)

## Models Compared

| Model | F1 Score |
|---|---|
| Logistic Regression (LR) | 1.0 |
| Decision Tree (DT) | 1.0 |
| Random Forest (RF) | 1.0 |
| K-Nearest Neighbors (KNN) | 1.0 |
| Support Vector Machine (SVM) | 1.0 |
| Gradient Boosting (GB) | 1.0 |
| XGBoost (XGB) | — |
| Gaussian Naive Bayes (NB) | 0.756 |

Naive Bayes was the clear underperformer; the rest reached (near-)perfect weighted F1 on the held-out split. `GridSearchCV` was used to tune Decision Tree, KNN, and Naive Bayes, and a hand-tuned Gradient Boosting model (`learning_rate=0.03`, `max_depth=3`, `n_estimators=200`, `subsample=0.8`) was selected as the final model.

## Inference & Submission

The same preprocessing steps (odor drop, stalk-root imputation, dropping missing ring-number rows, encoding via the fitted `ColumnTransformer`) are applied to `test.csv`, with one extra fix: `cap-shape` values of `"conical"` are mapped to `"convex"` to match categories seen during training. The tuned Gradient Boosting model then generates predictions, which are decoded back to `e`/`p` and written to `submission.csv`.

## Links

- **GitHub repo:** [mushroom-binary-classification](https://github.com/mdNotFound/mushroom-binary-classification)
- **Kaggle notebook:** [notebook0018d6a1b8](https://www.kaggle.com/code/notsonawaz/notebook0018d6a1b8)

## Tech Stack

- Python, pandas, NumPy
- scikit-learn (preprocessing, models, `GridSearchCV`)
- XGBoost
- seaborn (visualization)

## How to Run

1. Place `train.csv` and `test.csv` from the competition data in the expected input path
2. Run the notebook top to bottom
3. `submission.csv` is generated in the working directory, ready for Kaggle submission
