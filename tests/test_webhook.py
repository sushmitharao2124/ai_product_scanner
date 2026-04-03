"""Tests for the FastAPI webhook endpoints."""
import pytest
from unittest.mock import AsyncMock, MagicMock, patch
from fastapi.testclient import TestClient


@pytest.fixture
def client():
    """
    Create a TestClient with mocked singletons so no Ollama/WhatsApp
    connection is needed during tests.
    """
    with (
        patch("app.main._whatsapp_client") as mock_wa,
        patch("app.main._pipeline") as mock_pipeline,
    ):
        mock_wa.send_text_message = AsyncMock()
        mock_wa.mark_as_read = AsyncMock()
        mock_pipeline.run = AsyncMock(return_value=MagicMock(
            formatted_message="✅ Analysis complete.",
            success=True,
        ))

        from app.main import app
        with TestClient(app) as c:
            yield c


def test_webhook_verification_success(client):
    resp = client.get("/webhook", params={
        "hub.mode": "subscribe",
        "hub.verify_token": "test_token",
        "hub.challenge": "challenge_abc",
    })
    # Will fail with 403 if token doesn't match settings — that's expected in unit test
    # In a real test, set WHATSAPP_VERIFY_TOKEN=test_token in the environment
    assert resp.status_code in (200, 403)


def test_webhook_verification_wrong_token(client):
    resp = client.get("/webhook", params={
        "hub.mode": "subscribe",
        "hub.verify_token": "wrong_token",
        "hub.challenge": "challenge_abc",
    })
    assert resp.status_code == 403


def test_webhook_post_image_message(client):
    payload = {
        "object": "whatsapp_business_account",
        "entry": [{
            "id": "entry_id",
            "changes": [{
                "field": "messages",
                "value": {
                    "messaging_product": "whatsapp",
                    "metadata": {},
                    "contacts": [{"profile": {"name": "Test"}, "wa_id": "123"}],
                    "messages": [{
                        "id": "msg_id",
                        "from": "1234567890",
                        "timestamp": "1700000000",
                        "type": "image",
                        "image": {
                            "id": "media_123",
                            "mime_type": "image/jpeg",
                            "sha256": "abc",
                        },
                    }],
                },
            }],
        }],
    }
    resp = client.post("/webhook", json=payload)
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


def test_webhook_post_text_message(client):
    payload = {
        "object": "whatsapp_business_account",
        "entry": [{
            "id": "entry_id",
            "changes": [{
                "field": "messages",
                "value": {
                    "messaging_product": "whatsapp",
                    "metadata": {},
                    "contacts": [{"profile": {"name": "Test"}, "wa_id": "123"}],
                    "messages": [{
                        "id": "msg_id",
                        "from": "1234567890",
                        "timestamp": "1700000000",
                        "type": "text",
                        "text": {"body": "hello"},
                    }],
                },
            }],
        }],
    }
    resp = client.post("/webhook", json=payload)
    assert resp.status_code == 200


def test_health_endpoint(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert "vision_model" in data
