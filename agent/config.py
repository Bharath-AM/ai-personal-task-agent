"""Central configuration and logging setup.

All environment-dependent settings live here so that no other module
reads os.environ directly. A single .env file at the project root is
loaded once, explicitly, at import time.
"""

import logging
import os
from pathlib import Path
from zoneinfo import ZoneInfo

from dotenv import load_dotenv

# Project root = parent of the agent/ package directory.
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Explicit, single point where .env is loaded. Previously this happened
# implicitly through a transitive import chain, which was fragile.
load_dotenv(PROJECT_ROOT / ".env")


def _get_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return int(raw)
    except ValueError:
        raise RuntimeError(
            f"Environment variable {name} must be an integer, got: {raw!r}"
        ) from None


def _get_path(name: str, default: Path) -> Path:
    raw = os.getenv(name)
    return Path(raw) if raw else default


# --- LLM -----------------------------------------------------------------
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
# gpt-oss-120b reliably honors the strict tool-call schema we rely on for
# intent extraction (qwen models emit literal "None" strings for optional
# fields, which Groq rejects with HTTP 400).
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")

# --- Notion ---------------------------------------------------------------
NOTION_TOKEN = os.getenv("NOTION_TOKEN", "")
NOTION_DATABASE_ID = os.getenv("NOTION_DATABASE_ID", "")

# --- Google OAuth -----------------------------------------------------------
# Defaults are anchored to the project root so the app does not depend on
# the current working directory. Override with env vars if needed.
GOOGLE_TOKEN_PATH = _get_path("GOOGLE_TOKEN_PATH", PROJECT_ROOT / "token.json")
GOOGLE_CREDENTIALS_PATH = _get_path(
    "GOOGLE_CREDENTIALS_PATH", PROJECT_ROOT / "credentials.json"
)

# --- Scheduling preferences -------------------------------------------------
TIMEZONE_NAME = os.getenv("TIMEZONE", "Asia/Kolkata")
try:
    TIMEZONE = ZoneInfo(TIMEZONE_NAME)
except Exception as exc:
    raise RuntimeError(
        f"TIMEZONE env var is not a valid IANA timezone: {TIMEZONE_NAME!r}"
    ) from exc

WORK_START_HOUR = _get_int("WORK_START_HOUR", 9)
WORK_END_HOUR = _get_int("WORK_END_HOUR", 18)

if not (0 <= WORK_START_HOUR < WORK_END_HOUR <= 24):
    raise RuntimeError(
        "WORK_START_HOUR/WORK_END_HOUR must satisfy 0 <= start < end <= 24, "
        f"got {WORK_START_HOUR}-{WORK_END_HOUR}"
    )

# Default booking length when the user does not specify one.
DEFAULT_DURATION_HOURS = _get_int("DEFAULT_DURATION_HOURS", 2)
MAX_DURATION_HOURS = _get_int("MAX_DURATION_HOURS", 12)

# --- Logging ------------------------------------------------------------------
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()


def setup_logging() -> None:
    """Configure root logging once. Safe to call multiple times."""

    level = getattr(logging, LOG_LEVEL, None)
    if not isinstance(level, int):
        level = logging.INFO

    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        force=True,
    )

    # Third-party libraries are noisy at DEBUG/INFO; keep them restrained.
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("googleapiclient.discovery").setLevel(logging.WARNING)