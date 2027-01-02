import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
ENV_FILE = os.getenv("ENV_FILE", ".env")
load_dotenv(ROOT / ENV_FILE)

# LLM
OPENAI_API_KEY = os.environ["OPENAI_API_KEY"]
OPENAI_MODEL = os.environ["OPENAI_MODEL"]

# Database (read-only)
POSTGRES_HOST = os.getenv("POSTGRES_HOST", "localhost")
POSTGRES_PORT = int(os.getenv("POSTGRES_PORT", "5432"))
POSTGRES_DB = os.getenv("POSTGRES_DB", "olist")
READONLY_USER = os.environ["READONLY_USER"]
READONLY_PASSWORD = os.environ["READONLY_PASSWORD"]

# App settings (defaults in code, can be overridden from .env)
SEMANTIC_LAYER_PATH = ROOT / os.getenv("SEMANTIC_LAYER_PATH", "semantic/semantic_layer.yaml")
ROW_LIMIT = int(os.getenv("ROW_LIMIT", "100"))
QUERY_TIMEOUT_S = int(os.getenv("QUERY_TIMEOUT_S", "10"))

#embedding settings
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
EMBEDDING_DIM = 1536

# LLM-as-judge (ideally a stronger model than the one writing answers)
JUDGE_MODEL = os.getenv("JUDGE_MODEL", OPENAI_MODEL)

POSTGRES_SSLMODE = os.getenv("POSTGRES_SSLMODE", "").strip()
def ssl_connect_args() -> dict:
    """Extra connection arguments for SSL. Empty locally, {'sslmode': 'require'} on Neon."""
    return {"sslmode": POSTGRES_SSLMODE} if POSTGRES_SSLMODE else {}