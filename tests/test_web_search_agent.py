"""Tests for WebSearchAgent — mocks PubChem client and LLM chain."""
import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from app.agents.web_search_agent import WebSearchAgent
from app.models.ingredients import (
    Ingredient, IngredientRisk, IARCGroup, RiskLevel, RiskProfile
)
from app.models.pipeline import PipelineContext


def _make_context(raw_ingredients: list, flagged_names: list) -> PipelineContext:
    flagged = [
        IngredientRisk(
            ingredient=Ingredient(name=n, normalized_name=n.lower()),
            iarc_group=IARCGroup.GROUP_2B,
            concern_summary="Known risk",
            risk_level=RiskLevel.MODERATE,
        )
        for n in flagged_names
    ]
    safe = [i for i in raw_ingredients if i.lower() not in [n.lower() for n in flagged_names]]
    return PipelineContext(
        sender_phone="123",
        media_id="m1",
        raw_ingredients=raw_ingredients,
        risk_profile=RiskProfile(
            overall_risk=RiskLevel.MODERATE if flagged else RiskLevel.LOW,
            flagged_ingredients=flagged,
            safe_ingredients=safe,
            ingredient_count=len(raw_ingredients),
        ),
    )


@pytest.mark.asyncio
async def test_websearch_adds_new_risk():
    """PubChem finds data for an unknown ingredient; LLM classifies it as moderate."""
    mock_pubchem = MagicMock()
    mock_pubchem.fetch_safety_summary = AsyncMock(
        return_value="Benzophenone is a UV filter with potential carcinogenic properties (IARC Group 2B)."
    )

    agent = WebSearchAgent(pubchem_client=mock_pubchem)

    llm_json = '{"iarc_group": "Group 2B", "risk_level": "moderate", "concern_summary": "Possibly carcinogenic UV filter."}'
    with patch.object(agent, "_chain") as mock_chain:
        mock_chain.invoke = MagicMock(return_value=llm_json)

        context = _make_context(
            raw_ingredients=["methylparaben", "benzophenone", "water"],
            flagged_names=["methylparaben"],
        )
        result = await agent.run(context)

    flagged_names = [f.ingredient.name for f in result.risk_profile.flagged_ingredients]
    assert "benzophenone" in flagged_names
    assert "benzophenone" in result.web_enriched_ingredients
    assert result.risk_profile.overall_risk == RiskLevel.MODERATE


@pytest.mark.asyncio
async def test_websearch_skips_already_flagged():
    """Ingredients already flagged by RiskAgent are not re-queried."""
    mock_pubchem = MagicMock()
    mock_pubchem.fetch_safety_summary = AsyncMock(return_value="some text")

    agent = WebSearchAgent(pubchem_client=mock_pubchem)
    context = _make_context(
        raw_ingredients=["methylparaben"],
        flagged_names=["methylparaben"],
    )

    with patch.object(agent, "_chain") as mock_chain:
        mock_chain.invoke = MagicMock(return_value='{"iarc_group": "Not listed", "risk_level": "low", "concern_summary": "Safe."}')
        result = await agent.run(context)

    # methylparaben was already flagged — PubChem should not be called for it
    mock_pubchem.fetch_safety_summary.assert_not_called()


@pytest.mark.asyncio
async def test_websearch_pubchem_returns_nothing():
    """If PubChem has no data, the ingredient is left as-is (not flagged)."""
    mock_pubchem = MagicMock()
    mock_pubchem.fetch_safety_summary = AsyncMock(return_value=None)

    agent = WebSearchAgent(pubchem_client=mock_pubchem)
    context = _make_context(
        raw_ingredients=["water", "aloe vera"],
        flagged_names=[],
    )
    result = await agent.run(context)

    assert result.risk_profile.flagged_ingredients == []
    assert result.web_enriched_ingredients == []


@pytest.mark.asyncio
async def test_websearch_low_risk_not_added_to_flagged():
    """If LLM classifies the ingredient as low risk, it's not added to flagged list."""
    mock_pubchem = MagicMock()
    mock_pubchem.fetch_safety_summary = AsyncMock(return_value="Generally recognized as safe.")

    agent = WebSearchAgent(pubchem_client=mock_pubchem)
    context = _make_context(raw_ingredients=["glycerin"], flagged_names=[])

    with patch.object(agent, "_chain") as mock_chain:
        mock_chain.invoke = MagicMock(
            return_value='{"iarc_group": "Not listed", "risk_level": "low", "concern_summary": "Safe humectant."}'
        )
        result = await agent.run(context)

    assert result.risk_profile.flagged_ingredients == []
    assert result.web_enriched_ingredients == []


@pytest.mark.asyncio
async def test_websearch_respects_max_lookups():
    """Only MAX_LOOKUPS ingredients are queried, not all unknowns."""
    from app.agents.web_search_agent import MAX_LOOKUPS

    mock_pubchem = MagicMock()
    mock_pubchem.fetch_safety_summary = AsyncMock(return_value=None)

    agent = WebSearchAgent(pubchem_client=mock_pubchem)

    # Create more unknowns than MAX_LOOKUPS
    many_ingredients = [f"ingredient_{i}" for i in range(MAX_LOOKUPS + 5)]
    context = _make_context(raw_ingredients=many_ingredients, flagged_names=[])
    await agent.run(context)

    assert mock_pubchem.fetch_safety_summary.call_count == MAX_LOOKUPS


@pytest.mark.asyncio
async def test_websearch_no_risk_profile_is_noop():
    """If RiskAgent didn't run (no risk_profile), WebSearchAgent does nothing."""
    mock_pubchem = MagicMock()
    agent = WebSearchAgent(pubchem_client=mock_pubchem)
    context = PipelineContext(sender_phone="123", media_id="m1")
    result = await agent.run(context)

    mock_pubchem.fetch_safety_summary.assert_not_called()
    assert result.risk_profile is None
