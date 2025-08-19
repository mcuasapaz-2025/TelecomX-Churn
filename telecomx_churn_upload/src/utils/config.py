
from dataclasses import dataclass
from pathlib import Path

@dataclass
class Paths:
    ROOT: Path = Path(__file__).resolve().parents[2]
    RAW: Path = ROOT / "data" / "raw"
    PROCESSED: Path = ROOT / "data" / "processed"
    MODELS: Path = ROOT / "models"
    REPORTS: Path = ROOT / "reports"

DATA_FILE_CANDIDATES = [
    "telecomX.csv",
    "TelecomX.csv",
    "telco.csv",
    "datos.csv",
    "dataset.csv",
]

TARGET_CANDIDATES = ["Churn", "churn", "Evasion", "Evasión", "evasion", "Target", "target"]

RANDOM_STATE = 42
TEST_SIZE = 0.2
VAL_SIZE = 0.2
ID_COL_CANDIDATES = ["customerID", "CustomerID", "id", "ID"]
DATE_COL_CANDIDATES = ["SignupDate", "signup_date", "tenure_start", "StartDate"]
