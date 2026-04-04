"""
ScannerPipeline — coordinates the five agents in a sequential LCEL-inspired chain.

Data flow through PipelineContext:
  ImageAgent      → product_name, product_category, raw_ingredients
  RiskAgent       → risk_profile (local DB)
  WebSearchAgent  → risk_profile enriched with PubChem lookups for unknown ingredients
  RecommendationAgent → alternatives
  FormatterAgent  → formatted_message

Each agent mutates the shared PipelineContext object in place.
Errors are captured per-agent; the pipeline always returns a ScanResult.
"""
import logging
from typing import Optional

from app.agents.image_agent import ImageAgent
from app.agents.risk_agent import RiskAgent
from app.agents.web_search_agent import WebSearchAgent
from app.agents.recommendation_agent import RecommendationAgent
from app.agents.formatter_agent import FormatterAgent
from app.database.carcinogen_db import CarcinogenDatabase
from app.models.pipeline import PipelineContext, ScanResult
from app.services.open_food_facts import OpenFoodFactsClient
from app.services.pubchem_client import PubChemClient
from app.services.whatsapp_client import WhatsAppClient

logger = logging.getLogger(__name__)


class ScannerPipeline:
    """
    Constructed once at app startup and reused across requests.
    Thread-safe because each call creates a fresh PipelineContext.
    """

    def __init__(
        self,
        whatsapp_client: WhatsAppClient,
        off_client: OpenFoodFactsClient,
        carcinogen_db: CarcinogenDatabase,
        pubchem_client: Optional[PubChemClient] = None,
    ):
        self._agents = [
            ImageAgent(whatsapp_client),
            RiskAgent(carcinogen_db),
            WebSearchAgent(pubchem_client or PubChemClient()),
            RecommendationAgent(off_client),
            FormatterAgent(),
        ]

    async def run_with_bytes(self, image_bytes: bytes, sender_phone: str = "local") -> ScanResult:
        """
        Run the pipeline with raw image bytes instead of a WhatsApp media_id.
        Use this for the direct /scan REST endpoint, CLI, or Gradio UI.
        """
        context = PipelineContext(
            sender_phone=sender_phone,
            media_id="local",
            image_bytes=image_bytes,
        )
        return await self._run_context(context)

    async def run(self, sender_phone: str, media_id: str) -> ScanResult:
        context = PipelineContext(sender_phone=sender_phone, media_id=media_id)
        return await self._run_context(context)

    async def _run_context(self, context: PipelineContext) -> ScanResult:
        logger.info("Pipeline started — run_id=%s sender=%s", context.run_id, context.sender_phone)

        for agent in self._agents:
            context = await agent.run(context)
            if context.stage_failed and context.stage_failed == "ImageAgent":
                context = await self._agents[-1].run(context)
                break

        logger.info(
            "Pipeline completed — run_id=%s success=%s",
            context.run_id,
            context.stage_failed is None,
        )

        return ScanResult(
            run_id=context.run_id,
            success=context.stage_failed is None,
            formatted_message=context.formatted_message or "Analysis could not be completed.",
            product_name=context.product_name,
            product_category=context.product_category,
            risk_profile=context.risk_profile,
            alternatives=context.alternatives,
            error_message="; ".join(context.errors) if context.errors else None,
        )
