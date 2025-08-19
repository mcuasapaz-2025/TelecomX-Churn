
import streamlit as st
import pandas as pd
import joblib
from src.utils.io import auto_read_csv
from src.utils.config import Paths

st.set_page_config(page_title="Telecom X — Churn", layout="wide")
st.title("📉 Telecom X — Predicción de evasión de clientes (Churn)")

uploaded = st.sidebar.file_uploader("Sube CSV de clientes", type=["csv"])
if uploaded:
    df = pd.read_csv(uploaded)
else:
    try:
        df = auto_read_csv()
        st.sidebar.success("Usando data/raw/telecomX.csv")
    except Exception as e:
        st.info("Sube un CSV o coloca tu archivo como data/raw/telecomX.csv")
        df = None

if df is not None:
    st.subheader("Vista previa")
    st.dataframe(df.head(50))
    model_path = Paths.MODELS / "best_model.joblib"
    if model_path.exists():
        model = joblib.load(model_path)
        if st.sidebar.button("Predecir Churn"):
            try:
                proba = model.predict_proba(df)[:, 1]
                pred = (proba >= 0.5).astype(int)
                out = df.copy()
                out["churn_proba"] = proba
                out["churn_pred"] = pred
                st.success("Predicciones generadas")
                st.dataframe(out.head(100))
                st.download_button("Descargar predicciones", data=out.to_csv(index=False).encode("utf-8"), file_name="predicciones.csv")
            except Exception as e:
                st.error(f"Error: {e}")
    else:
        st.warning("Entrena primero: `python -m src.models.train`.")
