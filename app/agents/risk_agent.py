"""
RiskAgent — Stage 2 of the pipeline.

Pure deterministic lookup: no LLM required.
Cross-references the extracted ingredient list against the local
IARC/FDA carcinogen database and computes an overall risk level.
"""
import logging

from app.agents.base_agent import BaseAgent
from app.models.pipeline import PipelineContext
from app.models.ingredients import RiskProfile, RiskLevel
from app.database.carcinogen_db import CarcinogenDatabase

logger = logging.getLogger(__name__)


class RiskAgent(BaseAgent):
    agent_name = "RiskAgent"

    def __init__(self, db: CarcinogenDatabase):
        self._db = db

    async def _execute(self, context: PipelineContext) -> PipelineContext:
        if not context.raw_ingredients:
            logger.warning("[RiskAgent] No ingredients to analyse — skipping.")
            context.risk_profile = RiskProfile(
                overall_risk=RiskLevel.UNKNOWN,
                flagged_ingredients=[],
                safe_ingredients=[],
                ingredient_count=0,
            )
            return context

        flagged = self._db.batch_lookup(context.raw_ingredients)
        flagged_normalized = {r.ingredient.normalized_name for r in flagged}
        safe = [
            i for i in context.raw_ingredients
            if i.lower().strip() not in flagged_normalized
        ]

        overall = self._compute_overall(flagged)

        context.risk_profile = RiskProfile(
            overall_risk=overall,
            flagged_ingredients=flagged,
            safe_ingredients=safe,
            ingredient_count=len(context.raw_ingredients),
        )

        logger.info(
            "[RiskAgent] Risk=%s | Flagged=%d / Total=%d",
            overall.value,
            len(flagged),
            len(context.raw_ingredients),
        )
        return context

    @staticmethod
    def _compute_overall(flagged) -> RiskLevel:
        if not flagged:
            return RiskLevel.LOW
        levels = {r.risk_level for r in flagged}
        if RiskLevel.HIGH in levels:
            return RiskLevel.HIGH
        if RiskLevel.MODERATE in levels:
            return RiskLevel.MODERATE
        return RiskLevel.LOW
