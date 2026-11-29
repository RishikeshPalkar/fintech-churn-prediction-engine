import os
from pathlib import Path
from dotenv import load_dotenv
from sqlalchemy import create_engine, text
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# Load .env if present
load_dotenv()

DB_HOST = os.getenv("DB_HOST", "localhost")
DB_PORT = os.getenv("DB_PORT", "5432")
DB_NAME = os.getenv("DB_NAME", "churn_db")
DB_USER = os.getenv("DB_USER", "postgres")
DB_PASSWORD = os.getenv("DB_PASSWORD", "")

SQLITE_PATH = Path(__file__).resolve().parent.parent / "data" / "churn_analytics.db"

def get_engine(use_sqlite_fallback: bool = True):
    """
    Returns an active SQLAlchemy engine.
    Tries PostgreSQL first; if credentials fail or server unreachable,
    falls back to SQLite for local development so pipelines never break.
    """
    if DB_PASSWORD:
        pg_uri = f"postgresql://{DB_USER}:{DB_PASSWORD}@{DB_HOST}:{DB_PORT}/{DB_NAME}"
        try:
            engine = create_engine(pg_uri, echo=False)
            with engine.connect() as conn:
                conn.execute(text("SELECT 1"))
            logger.info(f"Connected to PostgreSQL database '{DB_NAME}' at {DB_HOST}:{DB_PORT}")
            return engine, "postgresql"
        except Exception as e:
            logger.warning(f"Could not connect to PostgreSQL: {e}")
            if not use_sqlite_fallback:
                raise
    
    if use_sqlite_fallback:
        sqlite_uri = f"sqlite:///{SQLITE_PATH}"
        logger.info(f"Using SQLite database engine at {SQLITE_PATH}")
        return create_engine(sqlite_uri, echo=False), "sqlite"
    
    raise ConnectionError("No database connection available.")

def test_connection():
    engine, dialect = get_engine()
    with engine.connect() as conn:
        res = conn.execute(text("SELECT 1")).scalar()
    return dialect, res == 1

if __name__ == "__main__":
    dialect, status = test_connection()
    print(f"Database active: {dialect} (Connection Test: {status})")
