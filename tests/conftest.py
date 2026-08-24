"""Shared test setup.

Sets dummy credentials BEFORE any application module is imported, so:
- agent.agent does not raise at import time,
- no test can accidentally hit real external APIs with real keys
  (load_dotenv never overrides variables that already exist).
"""

import os

os.environ.setdefault("GROQ_API_KEY", "test-groq-key")
os.environ.setdefault("NOTION_TOKEN", "test-notion-token")
os.environ.setdefault("NOTION_DATABASE_ID", "test-database-id")