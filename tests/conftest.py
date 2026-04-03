"""Shared pytest fixtures for all test modules."""
import pytest
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

from app.database.carcinogen_db import CarcinogenDatabase
from app.models.pipeline import PipelineContext
from app.services.whatsapp_client import WhatsAppClient
from app.services.open_food_facts import OpenFoodFactsClient

# Path to a small test image (1x1 white pixel JPEG)
_FIXTURE_IMAGE = Path(__file__).parent / "fixtures" / "sample_product.jpg"


@pytest.fixture(scope="session", autouse=True)
def create_fixture_image():
    """Create a minimal JPEG fixture for tests that need image bytes."""
    fixture_dir = Path(__file__).parent / "fixtures"
    fixture_dir.mkdir(exist_ok=True)
    if not _FIXTURE_IMAGE.exists():
        # Minimal valid JPEG bytes (1x1 white pixel)
        jpeg_bytes = (
            b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00"
            b"\xff\xdb\x00C\x00\x08\x06\x06\x07\x06\x05\x08\x07\x07\x07\t\t"
            b"\x08\n\x0c\x14\r\x0c\x0b\x0b\x0c\x19\x12\x13\x0f\x14\x1d\x1a"
            b"\x1f\x1e\x1d\x1a\x1c\x1c $.' \",#\x1c\x1c(7),01444\x1f'9=82<.342\x1e"
            b"\xff\xc0\x00\x0b\x08\x00\x01\x00\x01\x01\x01\x11\x00"
            b"\xff\xc4\x00\x1f\x00\x00\x01\x05\x01\x01\x01\x01\x01\x01\x00\x00"
            b"\x00\x00\x00\x00\x00\x00\x01\x02\x03\x04\x05\x06\x07\x08\t\n\x0b"
            b"\xff\xc4\x00\xb5\x10\x00\x02\x01\x03\x03\x02\x04\x03\x05\x05\x04"
            b"\x04\x00\x00\x01}\x01\x02\x03\x00\x04\x11\x05\x12!1A\x06\x13Qa"
            b"\xff\xda\x00\x08\x01\x01\x00\x00?\x00\xfb\xd4P\x00\x00\x00\xff\xd9"
        )
        _FIXTURE_IMAGE.write_bytes(jpeg_bytes)


@pytest.fixture
def sample_image_bytes() -> bytes:
    return _FIXTURE_IMAGE.read_bytes()


@pytest.fixture
def mock_whatsapp_client(sample_image_bytes) -> WhatsAppClient:
    client = MagicMock(spec=WhatsAppClient)
    client.download_media = AsyncMock(return_value=sample_image_bytes)
    client.send_text_message = AsyncMock(return_value={"messages": [{"id": "msg_id"}]})
    client.mark_as_read = AsyncMock(return_value=None)
    return client


@pytest.fixture
def mock_off_client() -> OpenFoodFactsClient:
    client = MagicMock(spec=OpenFoodFactsClient)
    client.search_safer_alternatives = AsyncMock(return_value=[])
    return client


@pytest.fixture
def db() -> CarcinogenDatabase:
    return CarcinogenDatabase()


@pytest.fixture
def base_context() -> PipelineContext:
    return PipelineContext(
        sender_phone="1234567890",
        media_id="test_media_id",
        product_name="Test Face Cream",
        product_category="face moisturizer",
        raw_ingredients=["methylparaben", "water", "glycerin"],
    )
