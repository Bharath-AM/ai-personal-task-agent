"""Google Calendar OAuth handling.

First-time authentication requires a browser (run the app locally once).
After that, token.json contains a refresh token and credentials can be
refreshed headlessly, which is what a server deployment needs.
"""

import logging

from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow

from agent.config import GOOGLE_CREDENTIALS_PATH, GOOGLE_TOKEN_PATH

logger = logging.getLogger(__name__)

SCOPES = [
    "https://www.googleapis.com/auth/calendar"
]


def get_google_credentials() -> Credentials:
    """Return valid Google Calendar credentials, refreshing if needed."""

    credentials = _load_saved_credentials()

    if credentials and credentials.valid:
        return credentials

    if (
        credentials
        and credentials.expired
        and credentials.refresh_token
    ):
        try:
            logger.info("Refreshing expired Google credentials")
            credentials.refresh(Request())
        except Exception as exc:
            # Refresh token revoked/expired: force a clean re-auth next run.
            logger.warning("Credential refresh failed (%s); removing token file", exc)
            try:
                GOOGLE_TOKEN_PATH.unlink(missing_ok=True)
            except OSError:
                pass
            raise RuntimeError(
                "Google credentials could not be refreshed "
                f"({exc}). Delete {GOOGLE_TOKEN_PATH} and re-run the app "
                "locally to sign in again."
            ) from exc

        _save_credentials(credentials)
        return credentials

    return _run_interactive_flow()


def _load_saved_credentials() -> Credentials | None:
    if not GOOGLE_TOKEN_PATH.exists():
        return None

    try:
        return Credentials.from_authorized_user_file(
            str(GOOGLE_TOKEN_PATH),
            SCOPES,
        )
    except Exception as exc:  # noqa: BLE001 - any corrupt token file must
        # degrade to re-authentication, never crash startup.
        logger.warning("Could not load %s (%s); re-authentication required",
                       GOOGLE_TOKEN_PATH, exc)
        return None


def _run_interactive_flow() -> Credentials:
    """Run the installed-app OAuth flow. Requires a local browser."""

    if not GOOGLE_CREDENTIALS_PATH.exists():
        raise RuntimeError(
            f"Google OAuth client file not found at {GOOGLE_CREDENTIALS_PATH}. "
            "Download 'Desktop app' credentials from Google Cloud Console "
            "and save them there (see README)."
        )

    flow = InstalledAppFlow.from_client_secrets_file(
        str(GOOGLE_CREDENTIALS_PATH),
        SCOPES,
    )

    logger.info("Starting interactive Google sign-in (browser required)")
    credentials = flow.run_local_server(port=0)

    _save_credentials(credentials)
    return credentials


def _save_credentials(credentials: Credentials) -> None:
    GOOGLE_TOKEN_PATH.parent.mkdir(parents=True, exist_ok=True)
    GOOGLE_TOKEN_PATH.write_text(credentials.to_json(), encoding="utf-8")
    logger.info("Saved Google token to %s", GOOGLE_TOKEN_PATH)