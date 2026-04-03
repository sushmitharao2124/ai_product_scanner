"""Tests for RiskAgent — deterministic DB lookup, no LLM needed."""
import pytest

from app.agents.risk_agent import RiskAgent
from app.models.ingredients import RiskLevel
from app.models.pipeline import PipelineContext


@pytest.mark.asyncio
async def test_risk_agent_flags_paraben(db):
    agent = RiskAgent(db)
    context = PipelineContext(
        sender_phone="123",
        media_id="m1",
        raw_ingredients=["methylparaben", "water", "glycerin"],
    )
    result = await agent.run(context)

    assert result.risk_profile is not None
    assert result.risk_profile.overall_risk == RiskLevel.MODERATE
    assert len(result.risk_profile.flagged_ingredients) >= 1
    flagged_names = [f.ingredient.normalized_name for f in result.risk_profile.flagged_ingredients]
    assert any("paraben" in n for n in flagged_names)


@pytest.mark.asyncio
async def test_risk_agent_flags_formaldehyde_as_high(db):
    agent = RiskAgent(db)
    context = PipelineContext(
        sender_phone="123",
        media_id="m1",
        raw_ingredients=["formaldehyde", "water"],
    )
    result = await agent.run(context)

    assert result.risk_profile.overall_risk == RiskLevel.HIGH


@pytest.mark.asyncio
async def test_risk_agent_safe_ingredients(db):
    agent = RiskAgent(db)
    context = PipelineContext(
        sender_phone="123",
        media_id="m1",
        raw_ingredients=["water", "aloe vera", "vitamin e"],
    )
    result = await agent.run(context)

    assert result.risk_profile.overall_risk == RiskLevel.LOW
    assert len(result.risk_profile.flagged_ingredients) == 0


@pytest.mark.asyncio
async def test_risk_agent_empty_ingredients(db):
    agent = RiskAgent(db)
    context = PipelineContext(
        sender_phone="123",
        media_id="m1",
        raw_ingredients=[],
    )
    result = await agent.run(context)

    assert result.risk_profile.overall_risk == RiskLevel.UNKNOWN
    assert result.risk_profile.ingredient_count == 0


@pytest.mark.asyncio
async def test_risk_agent_no_ingredients_field(db):
    agent = RiskAgent(db)
    context = PipelineContext(
        sender_phone="123",
        media_id="m1",
    )
    result = await agent.run(context)

    assert result.risk_profile.overall_risk == RiskLevel.UNKNOWN
