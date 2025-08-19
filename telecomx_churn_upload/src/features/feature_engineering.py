
import pandas as pd

def build_features(X: pd.DataFrame) -> pd.DataFrame:
    X = X.copy()
    if {"monthly_charges", "tenure"}.issubset(X.columns):
        X["est_total"] = X["monthly_charges"].fillna(0) * X["tenure"].fillna(0)
    for c in X.columns:
        if X[c].dtype == "O":
            X[c] = X[c].replace({
                "Yes": "Yes", "No": "No",
                "SI": "Yes", "NO": "No",
                "No internet service": "No",
                "No phone service": "No",
            }).astype("category")
    return X
