"""
FastAPI application — entry point for the WhatsApp webhook.

Two routes:
  GET  /webhook  — Meta's one-time webhook verification challenge
  POST /webhook  — incoming messages from users

All heavy pipeline work runs as a BackgroundTask so the webhook
responds to Meta within the required 20-second window.
"""
import logging
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import BackgroundTasks, FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.responses import PlainTextResponse

from app.config import settings
from app.database.carcinogen_db import carcinogen_db
from app.models.whatsapp import WhatsAppWebhookPayload
from app.orchestrator.pipeline import ScannerPipeline
from app.services.open_food_facts import OpenFoodFactsClient
from app.services.whatsapp_client import WhatsAppClient
from app.utils.logging_config import configure_logging

configure_logging(settings.log_level)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Singletons — created once at startup, shared across all requests
# ---------------------------------------------------------------------------
_whatsapp_client: Optional[WhatsAppClient] = None
_pipeline: Optional[ScannerPipeline] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _whatsapp_client, _pipeline
    logger.info("Initialising services…")

    _whatsapp_client = WhatsAppClient()
    off_client = OpenFoodFactsClient()
    _pipeline = ScannerPipeline(
        whatsapp_client=_whatsapp_client,
        off_client=off_client,
        carcinogen_db=carcinogen_db,
    )

    logger.info(
        "Ready — vision_model=%s text_model=%s carcinogen_db_entries=%d",
        settings.ollama_vision_model,
        settings.ollama_text_model,
        carcinogen_db.total_entries,
    )
    yield
    logger.info("Shutting down.")


app = FastAPI(
    title="AI Product Safety Scanner",
    description="WhatsApp bot that analyses product images for carcinogenic ingredients.",
    version="1.0.0",
    lifespan=lifespan,
)


# ---------------------------------------------------------------------------
# Webhook verification (GET) — called once when you register the webhook URL
# ---------------------------------------------------------------------------
@app.get("/webhook")
async def verify_webhook(
    hub_mode: Optional[str] = Query(default=None, alias="hub.mode"),
    hub_challenge: Optional[str] = Query(default=None, alias="hub.challenge"),
    hub_verify_token: Optional[str] = Query(default=None, alias="hub.verify_token"),
):
    if hub_mode == "subscribe" and hub_verify_token == settings.whatsapp_verify_token:
        logger.info("Webhook verification succeeded.")
        return PlainTextResponse(content=hub_challenge)
    logger.warning("Webhook verification failed — token mismatch.")
    raise HTTPException(status_code=403, detail="Verification token mismatch")


# ---------------------------------------------------------------------------
# Message receiver (POST) — called for every incoming WhatsApp event
# ---------------------------------------------------------------------------
@app.post("/webhook")
async def receive_webhook(request: Request, background_tasks: BackgroundTasks):
    """
    Meta expects a 200 OK within 20 seconds.
    Parse the payload synchronously, then dispatch work as a background task.
    """
    body = await request.json()
    logger.debug("Webhook payload: %s", body)

    try:
        payload = WhatsAppWebhookPayload(**body)
    except Exception as exc:
        logger.error("Failed to parse webhook payload: %s", exc)
        return {"status": "ignored"}  # always 200 to Meta

    for entry in payload.entry:
        for change in entry.changes:
            if change.field != "messages":
                continue
            for message in change.value.messages or []:
                if message.type == "image" and message.image:
                    background_tasks.add_task(
                        _handle_image,
                        sender_phone=message.from_number,
                        media_id=message.image.id,
                        message_id=message.id,
                    )
                elif message.type == "text":
                    background_tasks.add_task(
                        _handle_text,
                        sender_phone=message.from_number,
                        message_id=message.id,
                    )

    return {"status": "ok"}


# ---------------------------------------------------------------------------
# Background task handlers
# ---------------------------------------------------------------------------
async def _handle_image(sender_phone: str, media_id: str, message_id: str) -> None:
    """Download the image, run the full pipeline, send back the result."""
    try:
        await _whatsapp_client.mark_as_read(message_id)
        await _whatsapp_client.send_text_message(
            sender_phone,
            "🔬 Analysing your product… this may take 15–30 seconds.",
        )
        result = await _pipeline.run(sender_phone=sender_phone, media_id=media_id)
        await _whatsapp_client.send_text_message(sender_phone, result.formatted_message)
    except Exception as exc:
        logger.error("Error handling image for %s: %s", sender_phone, exc, exc_info=True)
        await _whatsapp_client.send_text_message(
            sender_phone,
            "❌ Something went wrong while analysing your product. Please try again.",
        )


async def _handle_text(sender_phone: str, message_id: str) -> None:
    """Respond to plain text messages with a usage hint."""
    await _whatsapp_client.mark_as_read(message_id)
    await _whatsapp_client.send_text_message(
        sender_phone,
        "👋 Hi! Send me a *photo of a product's ingredient label* and I'll analyse it "
        "for potential carcinogens and suggest safer alternatives.\n\n"
        "_Tip: Take a clear, close-up photo of the back of the product where the "
        "ingredients are listed._",
    )


# ---------------------------------------------------------------------------
# Direct scan endpoint — no WhatsApp required
# ---------------------------------------------------------------------------
@app.post("/scan")
async def scan_product(file: UploadFile = File(...)):
    """
    Upload a product image directly and receive a safety analysis.
    No WhatsApp account needed — great for testing and development.

    Usage:
        curl -X POST http://localhost:8000/scan \\
             -F "file=@/path/to/product.jpg"
    """
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image (JPEG, PNG, etc.)")

    image_bytes = await file.read()
    if not image_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty")

    result = await _pipeline.run_with_bytes(image_bytes)
    return {
        "run_id": result.run_id,
        "success": result.success,
        "message": result.formatted_message,
        "risk_level": result.risk_profile.overall_risk.value if result.risk_profile else "unknown",
        "flagged_ingredients": [
            {
                "name": r.ingredient.name,
                "risk_level": r.risk_level.value,
                "iarc_group": r.iarc_group.value,
                "concern": r.concern_summary,
            }
            for r in (result.risk_profile.flagged_ingredients if result.risk_profile else [])
        ],
        "alternatives": [
            {"product": a.product_name, "brand": a.brand, "reason": a.reason}
            for a in (result.alternatives or [])
        ],
        "error": result.error_message,
    }


# ---------------------------------------------------------------------------
# Health check
# ---------------------------------------------------------------------------
@app.get("/health")
async def health():
    return {
        "status": "ok",
        "vision_model": settings.ollama_vision_model,
        "text_model": settings.ollama_text_model,
        "carcinogen_db_entries": carcinogen_db.total_entries,
    }
