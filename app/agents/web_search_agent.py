"""
WebSearchAgent — Stage 2.5 of the pipeline (runs after RiskAgent).

For every ingredient that the local carcinogen DB did NOT flag, this agent
queries PubChem for safety/carcinogenicity data and uses a LangChain
ChatOllama chain to classify it into the same risk schema.

This turns the local DB from a static snapshot into a live-fallback system,
catching novel or obscure ingredients that aren't yet in carcinogens.json.

Limits:
  - Only processes ingredients not already flagged by RiskAgent.
  - Caps lookups at MAX_LOOKUPS per run to respect PubChem rate limits
    and keep latency acceptable.
  - Failures for individual ingredients are silently skipped (logged at DEBUG).
"""
import asyncio
import logging
from typing import Optional

from langchain_ollama import ChatOllama
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from app.agents.base_agent import BaseAgent
from app.models.pipeline import PipelineContext
from app.models.ingredients import (
    Ingredient,
    IngredientRisk,
    IARCGroup,
    RiskLevel,
)
from app.services.pubchem_client import PubChemClient
from app.config import settings

logger = logging.getLogger(__name__)

MAX_LOOKUPS = 5  # cap per pipeline run to avoid excess latency

_CLASSIFY_PROMPT = ChatPromptTemplate.from_template(
    """You are a toxicology expert. Based on the following safety data from PubChem,
classify the ingredient "{ingredient_name}".

Safety data:
{safety_text}

Respond with ONLY a JSON object — no markdown, no explanation:
{{
  "iarc_group": "<one of: Group 1, Group 2A, Group 2B, Group 3, Not listed>",
  "risk_level": "<one of: high, moderate, low>",
  "concern_summary": "<one sentence plain-English summary of the concern>"
}}

Rules:
- Group 1 → risk_level must be "high"
- Group 2A → risk_level must be "moderate" or "high"
- Group 2B → risk_level must be "moderate"
- Group 3 or Not listed → risk_level must be "low"
- If the data shows no cancer concern at all, use "Not listed" and "low".
"""
)

_IARC_MAP = {
    "group 1": IARCGroup.GROUP_1,
    "group 2a": IARCGroup.GROUP_2A,
    "group 2b": IARCGroup.GROUP_2B,
    "group 3": IARCGroup.GROUP_3,
    "not listed": IARCGroup.NOT_LISTED,
}

_RISK_MAP = {
    "high": RiskLevel.HIGH,
    "moderate": RiskLevel.MODERATE,
    "low": RiskLevel.LOW,
}


class WebSearchAgent(BaseAgent):
    agent_name = "WebSearchAgent"

    def __init__(self, pubchem_client: Optional[PubChemClient] = None):
        self._pubchem = pubchem_client or PubChemClient()
        self._llm = ChatOllama(
            model=settings.ollama_text_model,
            base_url=settings.ollama_base_url,
            temperature=0,
        )
        self._chain = _CLASSIFY_PROMPT | self._llm | StrOutputParser()

    async def _execute(self, context: PipelineContext) -> PipelineContext:
        if not context.risk_profile or not context.raw_ingredients:
            return context

        # Only search for ingredients the local DB didn't already flag
        already_flagged = {
            r.ingredient.normalized_name
            for r in context.risk_profile.flagged_ingredients
        }
        unknowns = [
            i for i in context.raw_ingredients
            if i.lower().strip() not in already_flagged
        ][:MAX_LOOKUPS]

        if not unknowns:
            logger.info("[WebSearchAgent] No unknown ingredients to look up.")
            return context

        logger.info(
            "[WebSearchAgent] Looking up %d unknown ingredient(s) on PubChem: %s",
            len(unknowns),
            unknowns,
        )

        # Run PubChem lookups concurrently
        tasks = [self._lookup_ingredient(name) for name in unknowns]
        new_risks = [r for r in await asyncio.gather(*tasks) if r is not None]

        if not new_risks:
            logger.info("[WebSearchAgent] No new risks found via PubChem.")
            return context

        # Merge new findings into the existing risk_profile
        rp = context.risk_profile
        rp.flagged_ingredients.extend(new_risks)

        # Remove newly flagged ingredients from the safe list
        newly_flagged_names = {r.ingredient.normalized_name for r in new_risks}
        rp.safe_ingredients = [
            i for i in rp.safe_ingredients
            if i.lower().strip() not in newly_flagged_names
        ]

        # Re-compute overall risk
        rp.overall_risk = _compute_overall(rp.flagged_ingredients)

        # Track which ingredients were enriched via web search
        context.web_enriched_ingredients = [r.ingredient.name for r in new_risks]

        logger.info(
            "[WebSearchAgent] Added %d new risk(s) via PubChem. Updated overall risk: %s",
            len(new_risks),
            rp.overall_risk.value,
        )
        return context

    async def _lookup_ingredient(self, name: str) -> Optional[IngredientRisk]:
        """
        Fetch PubChem safety text for one ingredient, then classify it
        with the LLM. Returns None if not found or classified as low-risk.
        """
        safety_text = await self._pubchem.fetch_safety_summary(name)
        if not safety_text:
            return None

        try:
            loop = asyncio.get_event_loop()
            raw: str = await loop.run_in_executor(
                None,
                self._chain.invoke,
                {"ingredient_name": name, "safety_text": safety_text},
            )
            parsed = _parse_classification(raw)
        except Exception as exc:
            logger.debug("[WebSearchAgent] LLM classification failed for '%s': %s", name, exc)
            return None

        risk_level = parsed.get("risk_level", RiskLevel.LOW)

        # Don't add to flagged list if the LLM says it's low risk
        if risk_level == RiskLevel.LOW:
            return None

        return IngredientRisk(
            ingredient=Ingredient(name=name, normalized_name=name.lower().strip()),
            iarc_group=parsed.get("iarc_group", IARCGroup.NOT_LISTED),
            fda_status="Source: PubChem (web lookup)",
            concern_summary=parsed.get("concern_summary", "Potential concern identified via PubChem."),
            risk_level=risk_level,
        )


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------

def _parse_classification(raw: str) -> dict:
    """Parse the LLM's JSON response into typed values."""
    import json, re
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    if not match:
        return {}
    try:
        data = json.loads(match.group())
    except json.JSONDecodeError:
        return {}

    return {
        "iarc_group": _IARC_MAP.get(data.get("iarc_group", "").lower(), IARCGroup.NOT_LISTED),
        "risk_level": _RISK_MAP.get(data.get("risk_level", "").lower(), RiskLevel.LOW),
        "concern_summary": data.get("concern_summary", ""),
    }


def _compute_overall(flagged) -> RiskLevel:
    if not flagged:
        return RiskLevel.LOW
    levels = {r.risk_level for r in flagged}
    if RiskLevel.HIGH in levels:
        return RiskLevel.HIGH
    if RiskLevel.MODERATE in levels:
        return RiskLevel.MODERATE
    return RiskLevel.LOW
