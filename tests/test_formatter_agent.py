"""Tests for FormatterAgent — mocks the LLM summary call."""
import pytest
from unittest.mock import AsyncMock, patch

from app.agents.formatter_agent import FormatterAgent
from app.models.ingredients import (
    Ingredient, IngredientRisk, IARCGroup, RiskLevel, RiskProfile, SaferAlternative
)
from app.models.pipeline import PipelineContext


def _make_context(risk_level: RiskLevel, flagged: bool = True) -> PipelineContext:
    flagged_ingredients = []
    if flagged:
        flagged_ingredients = [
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
        product_name="Test Face Cream",
        product_category="face moisturizer",
        raw_ingredients=["methylparaben", "water"],
        risk_profile=RiskProfile(
            overall_risk=risk_level,
            flagged_ingredients=flagged_ingredients,
            safe_ingredients=["water"],
            ingredient_count=2,
        ),
        alternatives=[
            SaferAlternative(
                product_name="Moisturizing Cream",
                brand="CeraVe",
                reason="Does not contain parabens",
            )
        ],
    )


@pytest.mark.asyncio
async def test_formatter_low_risk_no_llm():
    agent = FormatterAgent()
    context = _make_context(RiskLevel.LOW, flagged=False)
    result = await agent.run(context)

    assert result.formatted_message is not None
    assert "Test Face Cream" in result.formatted_message
    assert "✅" in result.formatted_message
    assert "informational purposes only" in result.formatted_message


@pytest.mark.asyncio
async def test_formatter_moderate_risk_uses_llm():
    agent = FormatterAgent()
    context = _make_context(RiskLevel.MODERATE)

    with patch.object(agent, "_summary_chain") as mock_chain:
        mock_chain.invoke = lambda _: "This product has moderate risk. Consider alternatives."
        result = await agent.run(context)

    assert "⚠️" in result.formatted_message
    assert "Methylparaben" in result.formatted_message
    assert "CeraVe" in result.formatted_message


@pytest.mark.asyncio
async def test_formatter_high_risk():
    agent = FormatterAgent()
    context = _make_context(RiskLevel.HIGH)
    context.risk_profile.overall_risk = RiskLevel.HIGH
    context.risk_profile.flagged_ingredients[0].risk_level = RiskLevel.HIGH

    with patch.object(agent, "_summary_chain") as mock_chain:
        mock_chain.invoke = lambda _: "High risk product — switch to safer alternatives."
        result = await agent.run(context)

    assert "🚨" in result.formatted_message


@pytest.mark.asyncio
async def test_formatter_error_on_image_agent_failure():
    agent = FormatterAgent()
    context = PipelineContext(
        sender_phone="123",
        media_id="m1",
        stage_failed="ImageAgent",
        errors=["ImageAgent: download failed"],
    )
    result = await agent.run(context)

    assert "❌" in result.formatted_message
    assert "ImageAgent" in result.formatted_message
