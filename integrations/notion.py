"""Notion client factory."""

import logging

from notion_client import Client

from agent.config import NOTION_DATABASE_ID, NOTION_TOKEN

logger = logging.getLogger(__name__)


def get_notion_client() -> Client:
    """Create and return an authenticated Notion client."""

    if not NOTION_TOKEN:
        raise RuntimeError(
            "NOTION_TOKEN is not configured. "
            "Set it in your .env file (see .env.example)."
        )

    return Client(auth=NOTION_TOKEN)


def get_data_source_id() -> str:
    """Return the configured Notion data source ID."""

    if not NOTION_DATABASE_ID:
        raise RuntimeError(
            "NOTION_DATABASE_ID is not configured. "
            "Set it in your .env file (see .env.example)."
        )

    return NOTION_DATABASE_ID