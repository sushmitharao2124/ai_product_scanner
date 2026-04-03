"""
WhatsApp Meta Cloud API client.
Handles media download and outbound message sending.
"""
import httpx
from app.config import settings

GRAPH_API_BASE = "https://graph.facebook.com/v19.0"


class WhatsAppClient:
    def __init__(self):
        self._headers = {
            "Authorization": f"Bearer {settings.whatsapp_access_token}",
            "Content-Type": "application/json",
        }
        self._phone_number_id = settings.whatsapp_phone_number_id

    async def download_media(self, media_id: str) -> bytes:
        """
        Two-step fetch:
        1. Resolve the temporary media URL from the Graph API.
        2. Download the binary content using the same bearer token.
        """
        async with httpx.AsyncClient(timeout=30.0) as client:
            # Step 1: get media URL
            url_resp = await client.get(
                f"{GRAPH_API_BASE}/{media_id}",
                headers=self._headers,
            )
            url_resp.raise_for_status()
            media_url = url_resp.json()["url"]

            # Step 2: download binary
            img_resp = await client.get(media_url, headers=self._headers)
            img_resp.raise_for_status()
            return img_resp.content

    async def send_text_message(self, to: str, message: str) -> dict:
        """Send a plain text message to a WhatsApp number."""
        payload = {
            "messaging_product": "whatsapp",
            "recipient_type": "individual",
            "to": to,
            "type": "text",
            "text": {"preview_url": False, "body": message},
        }
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.post(
                f"{GRAPH_API_BASE}/{self._phone_number_id}/messages",
                headers=self._headers,
                json=payload,
            )
            resp.raise_for_status()
            return resp.json()

    async def mark_as_read(self, message_id: str) -> None:
        """
        Mark an incoming message as read.
        This triggers the double blue-tick in WhatsApp.
        """
        payload = {
            "messaging_product": "whatsapp",
            "status": "read",
            "message_id": message_id,
        }
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.post(
                f"{GRAPH_API_BASE}/{self._phone_number_id}/messages",
                headers=self._headers,
                json=payload,
            )
            resp.raise_for_status()
