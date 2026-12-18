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
MODEL_RELOAD_INTERVAL_SECONDS = max(
    0.0,
    float(os.getenv("MODEL_RELOAD_INTERVAL_SECONDS", "30")),
)
# Optional Level 2 CPU-isolated Local LLM (e.g. http://127.0.0.1:11434 for Ollama or http://rail-llm:8080/v1)
# Default tuned for 2 vCPU / 15 GiB RAM VPS: Qwen2.5-3B-Instruct (~2 GB RAM), max 1 concurrent call, Tatkal rush auto-bypass
LOCAL_LLM_URL = os.getenv("LOCAL_LLM_URL", "").strip()
LOCAL_LLM_MODEL = os.getenv("LOCAL_LLM_MODEL", "qwen2.5:3b").strip()
LOCAL_LLM_TIMEOUT_SECONDS = max(
    1.0,
    float(os.getenv("LOCAL_LLM_TIMEOUT_SECONDS", "3.5")),
)
LOCAL_LLM_MAX_CONCURRENCY = max(
    1,
    int(os.getenv("LOCAL_LLM_MAX_CONCURRENCY", "1")),
)
LOCAL_LLM_TATKAL_BYPASS = os.getenv("LOCAL_LLM_TATKAL_BYPASS", "true").strip().lower() != "false"
