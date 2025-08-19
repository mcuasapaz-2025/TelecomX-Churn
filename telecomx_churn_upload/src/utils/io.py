
from pathlib import Path
import pandas as pd
from .config import Paths, DATA_FILE_CANDIDATES

def auto_read_csv(path: Path | None = None) -> pd.DataFrame:
    """Lee un CSV detectando delimitador (',' o ';') y codificación.
    Si `path` es None, busca en data/raw usando nombres candidatos."""
    if path is None:
        for name in DATA_FILE_CANDIDATES:
            p = Paths.RAW / name
            if p.exists():
                path = p
                break
    if path is None:
        raise FileNotFoundError(f"No se encontró dataset en {Paths.RAW}. "
                                f"Coloca tu archivo como 'telecomX.csv'.")

    with open(path, "rb") as f:
        head = f.read(1024)
    delim = ";" if head.count(b";") > head.count(b",") else ","

    try_encodings = ["utf-8-sig", "utf-8", "latin1"]
    last_err = None
    for enc in try_encodings:
        try:
            df = pd.read_csv(path, sep=delim, encoding=enc)
            return df
        except Exception as e:
            last_err = e
            continue
    raise RuntimeError(f"Error leyendo {path}: {last_err}")

def save_df(df: pd.DataFrame, name: str) -> Path:
    out = Paths.PROCESSED / name
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    return out
