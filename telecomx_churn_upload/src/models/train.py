
from pathlib import Path
import joblib, json
import numpy as np, pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, classification_report,
    confusion_matrix
)
from sklearn.model_selection import train_test_split
from imblearn.under_sampling import RandomUnderSampler

from src.utils.config import Paths, RANDOM_STATE, TEST_SIZE
from src.features.feature_engineering import build_features

def load_Xy():
    X = pd.read_csv(Paths.PROCESSED / "X.csv")
    y = pd.read_csv(Paths.PROCESSED / "y.csv")["target"]
    return X, y

def make_preprocess(X: pd.DataFrame) -> ColumnTransformer:
    num_cols = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
    cat_cols = X.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
    numeric = Pipeline([("scaler", StandardScaler(with_mean=False))])
    categoric = Pipeline([("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
    pre = ColumnTransformer([("num", numeric, num_cols), ("cat", categoric, cat_cols)], remainder="drop")
    return pre

def evaluate(y_true, y_prob, y_pred, model_name: str):
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
        "classification_report": classification_report(y_true, y_pred, zero_division=0),
    }
    (Paths.MODELS / f"{model_name}_metrics.json").write_text(json.dumps(metrics, indent=2))
    return metrics

def train_and_save():
    X, y = load_Xy()
    X = build_features(X)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE)
    rus = RandomUnderSampler(random_state=RANDOM_STATE)
    X_res, y_res = rus.fit_resample(X_train, y_train)
    pre = make_preprocess(X_res)
    candidates = {
        "logreg": LogisticRegression(max_iter=200, class_weight="balanced", random_state=RANDOM_STATE),
        "rf": RandomForestClassifier(n_estimators=400, random_state=RANDOM_STATE, class_weight="balanced"),
    }
    best_name, best_auc, best_pipe = None, -1, None
    for name, clf in candidates.items():
        pipe = Pipeline([("pre", pre), ("clf", clf)])
        pipe.fit(X_res, y_res)
        y_prob = pipe.predict_proba(X_test)[:, 1]
        y_pred = (y_prob >= 0.5).astype(int)
        m = evaluate(y_test, y_prob, y_pred, model_name=name)
        if m["roc_auc"] > best_auc:
            best_name, best_auc, best_pipe = name, m["roc_auc"], pipe
    joblib.dump(best_pipe, Paths.MODELS / "best_model.joblib")
    (Paths.MODELS / "best_model.txt").write_text(best_name)
    print(f"Mejor modelo: {best_name} | ROC AUC={best_auc:.3f}")
    return best_name, best_auc

if __name__ == "__main__":
    train_and_save()
