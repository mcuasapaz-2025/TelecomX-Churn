
# Challenge: Telecom X — Análisis de Evasión de Clientes (Churn)

Solución *end-to-end* lista para ejecutar del desafío **Telecom X**.
Coloca tu dataset en `data/raw/telecomX.csv` (el lector detecta `,` o `;`).

## Estructura
```
telecomx_churn_project/
├── app/                    # Streamlit (dashboard interactivo)
├── data/
│   ├── raw/                # Coloca aquí tu CSV original (telecomX.csv)
│   └── processed/          # Salidas intermedias (post-ETL)
├── models/                 # Modelos y artefactos (.joblib, métricas)
├── notebooks/              # Jupyter notebooks (EDA, Modelado, Interpretabilidad)
├── reports/                # Reporte final en Markdown
└── src/                    # Código (ETL, features, modelos, utils, plots)
```

## Requisitos
Python 3.10+ y:
```bash
pip install -r requirements.txt
```

## Cómo usar
1. Copia tu CSV a `data/raw/telecomX.csv`.
2. Ejecuta notebooks: `01_ETL.ipynb` → `02_EDA.ipynb` → `03_Modelado.ipynb` → `04_Interpretabilidad.ipynb`.
3. Lanza el dashboard:
```bash
streamlit run app/streamlit_app.py
```

© 2025
