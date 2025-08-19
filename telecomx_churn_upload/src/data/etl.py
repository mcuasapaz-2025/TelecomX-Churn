
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Tuple
from src.utils.io import auto_read_csv, save_df
from src.utils.config import TARGET_CANDIDATES

STANDARD_MAP = {
    "customerID": "customer_id",
    "gender": "gender",
    "SeniorCitizen": "senior_citizen",
    "Partner": "partner",
    "Dependents": "dependents",
    "tenure": "tenure",
    "PhoneService": "phone_service",
    "MultipleLines": "multiple_lines",
    "InternetService": "internet_service",
    "OnlineSecurity": "online_security",
    "OnlineBackup": "online_backup",
    "DeviceProtection": "device_protection",
    "TechSupport": "tech_support",
    "StreamingTV": "streaming_tv",
    "StreamingMovies": "streaming_movies",
    "Contract": "contract",
    "PaperlessBilling": "paperless_billing",
    "PaymentMethod": "payment_method",
    "MonthlyCharges": "monthly_charges",
    "TotalCharges": "total_charges",
    "Churn": "churn"
}

def unify_columns(df: pd.DataFrame) -> pd.DataFrame:
    cols = {c: STANDARD_MAP.get(c, c) for c in df.columns}
    df = df.rename(columns=cols)
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
    return df

def identify_target(df: pd.DataFrame) -> str | None:
    for cand in TARGET_CANDIDATES:
        c = cand.strip().lower()
        if c in df.columns:
            return c
    return None

def basic_clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for c in df.columns:
        if df[c].dtype == "O":
            df[c] = df[c].astype(str).str.strip().replace({"": pd.NA})
    for c in ["monthly_charges", "total_charges", "tenure"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df

def split_features_target(df: pd.DataFrame, target: str) -> Tuple[pd.DataFrame, pd.Series]:
    X = df.drop(columns=[target])
    y = df[target].astype(str).str.lower().map({
        "yes":1, "si":1, "1":1, "true":1, "y":1, "t":1, "churn":1, "evasion":1
    }).fillna(0).astype(int)
    return X, y

def run_etl(path: Path | None = None):
    df = auto_read_csv(path)
    df = unify_columns(df)
    target = identify_target(df)
    if not target:
        raise ValueError("No se encontró la columna target. Configura una en src/utils/config.py")
    df = basic_clean(df)
    df = df.dropna(how="all").drop_duplicates()
    save_df(df, "dataset_clean.csv")
    X, y = split_features_target(df, target)
    save_df(X, "X.csv"); save_df(pd.DataFrame({"target": y}), "y.csv")
    return X, y, target

if __name__ == "__main__":
    run_etl()
