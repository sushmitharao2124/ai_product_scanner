"""Tests for RecommendationAgent."""
import pytest
from unittest.mock import AsyncMock

from app.agents.recommendation_agent import RecommendationAgent
from app.models.ingredients import (
    Ingredient, IngredientRisk, IARCGroup, RiskLevel, RiskProfile, SaferAlternative
)
from app.models.pipeline import PipelineContext
from app.services.open_food_facts import OpenFoodFactsClient


def _make_context(risk_level: RiskLevel) -> PipelineContext:
    flagged = []
    if risk_level != RiskLevel.LOW:
        flagged = [
            IngredientRisk(
                ingredient=Ingredient(name="Methylparaben", normalized_name="methylparaben"),
                iarc_group=IARCGroup.GROUP_2B,
                concern_summary="Linked to potential endocrine disruption",
                risk_level=RiskLevel.MODERATE,
            )
        ]
    return PipelineContext(
        sender_phone="123",
        media_id="m1",
        product_name="Test Lotion",
        product_category="face moisturizer",
        raw_ingredients=["methylparaben", "water"],
        risk_profile=RiskProfile(
            overall_risk=risk_level,
            flagged_ingredients=flagged,
            safe_ingredients=["water"],
            ingredient_count=2,
        ),
    )


@pytest.mark.asyncio
async def test_no_recommendations_for_low_risk(mock_off_client):
    agent = RecommendationAgent(mock_off_client)
    context = _make_context(RiskLevel.LOW)
    result = await agent.run(context)

    assert result.alternatives == []
    mock_off_client.search_safer_alternatives.assert_not_called()


@pytest.mark.asyncio
async def test_uses_off_api_for_moderate_risk(mock_off_client):
    mock_off_client.search_safer_alternatives = AsyncMock(
        return_value=[
            SaferAlternative(
                product_name="Natural Cream",
                brand="Organic Co",
                reason="No parabens",
            )
        ]
    )
    agent = RecommendationAgent(mock_off_client)
    context = _make_context(RiskLevel.MODERATE)
    result = await agent.run(context)

    assert len(result.alternatives) == 1
    assert result.alternatives[0].brand == "Organic Co"


@pytest.mark.asyncio
async def test_static_fallback_when_off_returns_nothing(mock_off_client):
    mock_off_client.search_safer_alternatives = AsyncMock(return_value=[])
    agent = RecommendationAgent(mock_off_client)
    context = _make_context(RiskLevel.MODERATE)
    # "face moisturizer" should trigger the "face" fallback key
    result = await agent.run(context)

    assert len(result.alternatives) > 0
    brands = [a.brand for a in result.alternatives]
    assert any(b in ("CeraVe", "Vanicream", "Kiehl's") for b in brands)
