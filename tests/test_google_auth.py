"""Tests for Google OAuth credential handling.

File paths are redirected to tmp_path and network calls are faked.
"""

import json
from datetime import UTC, datetime, timedelta

import pytest

import auth.google_auth as ga


def _future_expiry():
    return (datetime.now(UTC) + timedelta(hours=1)).isoformat()


def _past_expiry():
    return (datetime.now(UTC) - timedelta(hours=1)).isoformat()


def _write_token(path, expiry):
    path.write_text(
        json.dumps(
            {
                "token": "access-token",
                "refresh_token": "refresh-token",
                "token_uri": "https://oauth2.googleapis.com/token",
                "client_id": "client-id",
                "client_secret": "client-secret",
                "scopes": ga.SCOPES,
                "expiry": expiry,
            }
        ),
        encoding="utf-8",
    )


@pytest.fixture(autouse=True)
def _redirect_paths(tmp_path, monkeypatch):
    monkeypatch.setattr(ga, "GOOGLE_TOKEN_PATH", tmp_path / "token.json")
    monkeypatch.setattr(
        ga, "GOOGLE_CREDENTIALS_PATH", tmp_path / "credentials.json"
    )


class TestValidToken:
    def test_valid_saved_credentials_returned_without_refresh(
        self, tmp_path, monkeypatch
    ):
        _write_token(ga.GOOGLE_TOKEN_PATH, _future_expiry())

        def no_refresh(self, request):
            raise AssertionError("must not refresh a valid token")

        monkeypatch.setattr(ga.Credentials, "refresh", no_refresh)

        creds = ga.get_google_credentials()
        assert creds.valid is True


class TestRefreshFlow:
    def test_expired_token_is_refreshed_and_persisted(self, tmp_path,
                                                      monkeypatch):
        _write_token(ga.GOOGLE_TOKEN_PATH, _past_expiry())

        refreshed = {}

        def fake_refresh(self, request):
            refreshed["called"] = True
            object.__setattr__(self, "token", "fresh-access-token")
            object.__setattr__(self, "expiry",
                               datetime.now(UTC) + timedelta(hours=1))

        monkeypatch.setattr(ga.Credentials, "refresh", fake_refresh)
        monkeypatch.setattr(ga, "Request", lambda: object())

        creds = ga.get_google_credentials()

        assert refreshed.get("called") is True
        assert creds.token == "fresh-access-token"

        # The refreshed token must be written back to disk.
        saved = json.loads(ga.GOOGLE_TOKEN_PATH.read_text(encoding="utf-8"))
        assert saved["token"] == "fresh-access-token"

    def test_failed_refresh_raises_clear_error_and_removes_token(
        self, tmp_path, monkeypatch
    ):
        _write_token(ga.GOOGLE_TOKEN_PATH, _past_expiry())

        def failing_refresh(self, request):
            raise RuntimeError("refresh token revoked")

        monkeypatch.setattr(ga.Credentials, "refresh", failing_refresh)
        monkeypatch.setattr(ga, "Request", lambda: object())

        with pytest.raises(RuntimeError) as excinfo:
            ga.get_google_credentials()

        assert "could not be refreshed" in str(excinfo.value)
        assert not ga.GOOGLE_TOKEN_PATH.exists()


class TestMissingCredentials:
    def test_no_files_raises_with_guidance(self):
        with pytest.raises(RuntimeError) as excinfo:
            ga.get_google_credentials()
        assert "credentials" in str(excinfo.value).lower()

    def test_corrupt_token_falls_back_to_flow_error(self, tmp_path):
        ga.GOOGLE_TOKEN_PATH.write_text("{not valid json", encoding="utf-8")

        with pytest.raises(RuntimeError) as excinfo:
            ga.get_google_credentials()
        assert "credentials" in str(excinfo.value).lower()


class TestInteractiveFlow:
    def test_missing_client_secrets_message_names_the_file(self, monkeypatch):
        # No token file exists; the interactive flow should complain about
        # the missing credentials.json specifically.
        with pytest.raises(RuntimeError) as excinfo:
            ga.get_google_credentials()
        assert "credentials.json" in str(excinfo.value)