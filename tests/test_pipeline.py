"""Integration test for ScannerPipeline — mocks all external I/O."""
import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from app.database.carcinogen_db import CarcinogenDatabase
from app.models.ingredients import RiskLevel
from app.orchestrator.pipeline import ScannerPipeline
from app.services.open_food_facts import OpenFoodFactsClient
from app.services.whatsapp_client import WhatsAppClient


@pytest.mark.asyncio
async def test_pipeline_full_run(mock_whatsapp_client, mock_off_client, db):
    """
    End-to-end pipeline run with the ImageAgent's LLM call mocked.
    Verifies that context is correctly passed through all four agents
    and a formatted message is produced.
    """
    pipeline = ScannerPipeline(
        whatsapp_client=mock_whatsapp_client,
        off_client=mock_off_client,
        carcinogen_db=db,
    )

    # Mock only the LLM chain inside ImageAgent so no Ollama server is needed
    mock_parsed = {
        "product_name": "Acme Face Cream",
        "product_category": "face moisturizer",
        "ingredients": ["methylparaben", "water", "glycerin"],
    }

    with patch("app.agents.image_agent.ImageAgent._execute", new_callable=AsyncMock) as mock_exec:
        async def fake_image_execute(context):
            context.product_name = mock_parsed["product_name"]
            context.product_category = mock_parsed["product_category"]
            context.raw_ingredients = mock_parsed["ingredients"]
            context.image_bytes = b"fake"
            return context

        mock_exec.side_effect = fake_image_execute

        # Also mock FormatterAgent's LLM summary
        with patch("app.agents.formatter_agent.FormatterAgent._generate_summary", new_callable=AsyncMock) as mock_summary:
            mock_summary.return_value = "This product contains parabens. Consider safer alternatives."

            result = await pipeline.run(sender_phone="123", media_id="m1")

    assert result.success is True
    assert result.formatted_message is not None
    assert "Acme Face Cream" in result.formatted_message
    assert result.risk_profile is not None
    assert result.risk_profile.overall_risk == RiskLevel.MODERATE


@pytest.mark.asyncio
async def test_pipeline_image_agent_failure(mock_whatsapp_client, mock_off_client, db):
    """If ImageAgent fails, the pipeline should still return an error message."""
    pipeline = ScannerPipeline(
        whatsapp_client=mock_whatsapp_client,
        off_client=mock_off_client,
        carcinogen_db=db,
    )

    with patch("app.agents.image_agent.ImageAgent._execute", new_callable=AsyncMock) as mock_exec:
        mock_exec.side_effect = RuntimeError("Ollama timeout")

        result = await pipeline.run(sender_phone="123", media_id="m1")

    assert result.success is False
    assert "❌" in result.formatted_message
    assert result.error_message is not None
