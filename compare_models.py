
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    precision_score, recall_score, f1_score,
    average_precision_score, confusion_matrix
)

df = pd.read_csv("creditcard.csv")
X = df.drop("Class", axis=1)
y = df["Class"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Reproduce the exact preprocessing used by Logistic Regression
scaler = StandardScaler()
X_train_scaled = X_train.copy()
X_test_scaled = X_test.copy()

X_train_scaled[["Amount", "Time"]] = scaler.fit_transform(
    X_train[["Amount", "Time"]]
)
X_test_scaled[["Amount", "Time"]] = scaler.transform(
    X_test[["Amount", "Time"]]
)

models = {
    "Logistic Regression": (
        joblib.load("logistic_model.pkl"), X_test_scaled
    ),
    "Random Forest": (
        joblib.load("random_forest_model.pkl"), X_test
    ),
    "XGBoost": (
        joblib.load("xgboost_model.pkl"), X_test
    )
}

results = []

for name, (model, features) in models.items():
    pred = model.predict(features)
    prob = model.predict_proba(features)[:, 1]
    tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()

    results.append({
        "Model": name,
        "Precision": precision_score(y_test, pred, zero_division=0),
        "Recall": recall_score(y_test, pred, zero_division=0),
        "F1": f1_score(y_test, pred, zero_division=0),
        "Average Precision": average_precision_score(y_test, prob),
        "False Positives": fp,
        "Frauds Missed": fn
    })

results_df = pd.DataFrame(results)
print(results_df.round(4).to_string(index=False))
results_df.to_csv("model_comparison.csv", index=False)
