# Heart Failure Prediction

A machine learning project that predicts whether a patient has heart disease from 11 clinical features. The notebook covers data cleaning, a leakage-safe preprocessing pipeline, a 4-model comparison with cross-validation, and hyperparameter tuning of a Random Forest optimized for **recall**.

## Results

Final model: tuned Random Forest (`max_depth=5`, `n_estimators=100`), evaluated once on a held-out test set (20% of the data, 184 patients).

| Metric | Score |
|---|---|
| Accuracy | 0.84 |
| Recall (heart disease) | 0.86 |
| Precision (heart disease) | 0.88 |
| ROC-AUC | 0.92 |

Confusion matrix: 59 TN, 13 FP, 16 FN, 96 TP.

### Model comparison (5-fold cross-validation on the training set)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.858 | 0.857 | 0.889 | 0.872 | 0.921 |
| Gradient Boosting | 0.854 | 0.853 | 0.884 | 0.867 | 0.915 |
| SVM | 0.858 | 0.855 | 0.889 | 0.871 | 0.913 |
| Random Forest | 0.862 | 0.858 | 0.894 | 0.875 | 0.912 |

The models perform very similarly. Random Forest was chosen for tuning because it had the best accuracy, recall, and F1 in cross-validation. Logistic Regression is a strong, more interpretable alternative.

## Approach

1. **EDA and data quality checks:** missing values, duplicates, descriptive statistics, boxplots.
2. **Cleaning:**
   - 1 row with `RestingBP = 0` was dropped (physiologically impossible).
   - `Cholesterol = 0` (172 rows, 171 after the drop above) was treated as missing and converted to NaN, then imputed inside the pipeline.
   - Negative `Oldpeak` values were kept, since negative ST depression can occur clinically.
3. **Preprocessing:** `Pipeline` + `ColumnTransformer` so all transformations are fitted on the training data only (no data leakage).
   - Numeric: median imputation, then standard scaling
   - Categorical: most-frequent imputation, then one-hot encoding
   - Binary: most-frequent imputation
4. **Model comparison:** Logistic Regression, Random Forest, SVM, Gradient Boosting with 5-fold cross-validation (accuracy, precision, recall, F1, ROC-AUC).
5. **Tuning:** `GridSearchCV` on Random Forest with **recall** as the scoring metric, since missing a sick patient (false negative) is costlier than a false alarm in a medical setting.
6. **Final evaluation:** confusion matrix, classification report, and ROC-AUC on the held-out test set.

## Dataset

[Heart Failure Prediction Dataset](https://www.kaggle.com/datasets/fedesoriano/heart-failure-prediction) by fedesoriano on Kaggle: 918 rows, 11 features, and a binary target (`HeartDisease`). See [`data/README.md`](data/README.md) for details, the license, and download instructions.

## Project Structure

```
heart-failure-prediction/
├── README.md
├── requirements.txt
├── notebooks/
│   └── Heart_Failure.ipynb
└── data/
    ├── README.md
    └── heart.csv
```

## How to Run

```bash
# 1. Clone the repository
git clone https://github.com/naaresn/heart-failure-prediction.git
cd heart-failure-prediction

# 2. Install dependencies
pip install -r requirements.txt

# 3. Open the notebook
jupyter notebook notebooks/Heart_Failure.ipynb
```

The notebook was originally written in Google Colab and reads the data from `/content/heart.csv`. When running locally, change that line to:

```python
df = pd.read_csv("../data/heart.csv")
```

## Possible Improvements

- Tune the decision threshold to push recall higher.
- Add feature importance or SHAP analysis for interpretation.
- Try better imputation for cholesterol (e.g., KNN or model-based) instead of the median.
- Save the final pipeline with `joblib` and build a small demo app.

## License and Attribution

The dataset is distributed under the [Open Database License (ODbL) v1.0](http://opendatacommons.org/licenses/odbl/1.0/); the database contents are © the original authors. Please see [`data/README.md`](data/README.md) for the full attribution.
