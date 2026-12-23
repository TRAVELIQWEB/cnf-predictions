import os
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = Path(os.getenv("MODEL_PATH", PROJECT_ROOT / "models" / "confirmation_model.joblib"))
SEARCH_MODEL_PATH = Path(
    os.getenv("SEARCH_MODEL_PATH", PROJECT_ROOT / "models" / "search_nlu_model.joblib")
)
CONVERSATION_MODEL_PATH = Path(
    os.getenv(
        "CONVERSATION_MODEL_PATH",
        PROJECT_ROOT / "models" / "conversation_model.joblib",
    )
)
APP_ENV = os.getenv("APP_ENV", "development").strip().lower()
API_KEY = os.getenv("API_KEY", "")
WALLET_API_KEY = os.getenv("WALLET_API_KEY", "")
MODEL_RELOAD_INTERVAL_SECONDS = max(
    0.0,
    float(os.getenv("MODEL_RELOAD_INTERVAL_SECONDS", "30")),
)
