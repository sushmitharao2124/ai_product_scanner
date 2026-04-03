"""
FormatterAgent — Stage 4 (final) of the pipeline.

Assembles the final WhatsApp message from the structured data in PipelineContext.
For MODERATE/HIGH risk products it optionally generates a richer summary sentence
via the LangChain text model (ChatOllama).

Falls back to a template-based summary if the LLM call fails or risk is LOW.
"""
import asyncio
import logging

from langchain_ollama import ChatOllama
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from app.agents.base_agent import BaseAgent
from app.models.pipeline import PipelineContext
from app.models.ingredients import RiskLevel
from app.config import settings

logger = logging.getLogger(__name__)

_RISK_EMOJI = {
    RiskLevel.LOW: "✅",
    RiskLevel.MODERATE: "⚠️",
    RiskLevel.HIGH: "🚨",
    RiskLevel.UNKNOWN: "❓",
}

_SUMMARY_PROMPT = ChatPromptTemplate.from_template(
    """You are a consumer health advisor. Write a 2-sentence plain-language summary \
for a general consumer about this product safety scan result.
Be factual and not alarmist. Do NOT use markdown. Output only the summary.

Product: {product_name}
Risk level: {risk_level}
Flagged ingredients: {flagged_list}
Safer alternatives: {alt_list}"""
)


class FormatterAgent(BaseAgent):
    agent_name = "FormatterAgent"

    def __init__(self):
        self._llm = ChatOllama(
            model=settings.ollama_text_model,
            base_url=settings.ollama_base_url,
            temperature=0.4,
        )
        self._summary_chain = _SUMMARY_PROMPT | self._llm | StrOutputParser()

    async def _execute(self, context: PipelineContext) -> PipelineContext:
        # If a critical earlier stage failed, return an error message
        if context.stage_failed and context.stage_failed not in (
            "RecommendationAgent",
        ):
            context.formatted_message = self._error_message(context)
            return context

        rp = context.risk_profile
        risk_level = rp.overall_risk if rp else RiskLevel.UNKNOWN
        risk_emoji = _RISK_EMOJI.get(risk_level, "❓")
        risk_label = risk_level.value.capitalize()

        # --- Ingredients of concern block ---
        if rp and rp.flagged_ingredients:
            concern_lines = [
                f"  • *{fi.ingredient.name}* — {fi.concern_summary} ({fi.iarc_group.value})"
                for fi in rp.flagged_ingredients
            ]
            concern_block = "\n".join(concern_lines)
        else:
            concern_block = "  None detected"

        # --- Alternatives block ---
        alts = context.alternatives or []
        if alts:
            alt_lines = []
            for alt in alts[:3]:
                label = f"{alt.brand} {alt.product_name}".strip()
                if alt.off_url:
                    alt_lines.append(f"  • {label}")
                else:
                    alt_lines.append(f"  • {label}")
            alt_block = "\n".join(alt_lines)
        else:
            alt_block = "  No specific alternatives found"

        # --- Summary sentence ---
        summary = await self._generate_summary(context)

        context.formatted_message = (
            f"🔍 *Product Identified:* {context.product_name or 'Unknown'}\n"
            f"{risk_emoji} *Risk Level:* {risk_label}\n\n"
            f"⚗️ *Ingredients of Concern:*\n{concern_block}\n\n"
            f"✅ *Safer Alternatives:*\n{alt_block}\n\n"
            f"💡 *Summary:* {summary}\n\n"
            f"_⚠️ This is for informational purposes only and is not medical advice. "
            f"Always consult a healthcare professional for health concerns._"
        )
        return context

    async def _generate_summary(self, context: PipelineContext) -> str:
        """Use ChatOllama to generate a natural-language summary for moderate/high risk."""
        rp = context.risk_profile
        risk_level = rp.overall_risk if rp else RiskLevel.UNKNOWN

        if risk_level == RiskLevel.LOW:
            return (
                "No significant carcinogen concerns were detected in the identified ingredients. "
                "Always check the full label for updates."
            )

        flagged_list = ", ".join(
            fi.ingredient.name for fi in (rp.flagged_ingredients if rp else [])
        ) or "none"
        alt_list = ", ".join(
            f"{a.brand} {a.product_name}".strip()
            for a in (context.alternatives or [])[:3]
        ) or "none found"

        try:
            loop = asyncio.get_event_loop()
            summary = await loop.run_in_executor(
                None,
                self._summary_chain.invoke,
                {
                    "product_name": context.product_name or "Unknown",
                    "risk_level": risk_level.value,
                    "flagged_list": flagged_list,
                    "alt_list": alt_list,
                },
            )
            return summary.strip()
        except Exception as exc:
            logger.warning("[FormatterAgent] LLM summary failed: %s", exc)
            if risk_level == RiskLevel.HIGH:
                return (
                    "This product contains ingredients classified as known or probable carcinogens. "
                    "Consider switching to one of the safer alternatives listed above."
                )
            return (
                "This product contains ingredients that may carry some health risk. "
                "Use with caution and consider the safer alternatives listed above."
            )

    @staticmethod
    def _error_message(context: PipelineContext) -> str:
        return (
            "❌ Sorry, I was unable to fully analyse this product image.\n\n"
            "Please try:\n"
            "  • A clearer photo of the ingredient label\n"
            "  • A well-lit, close-up shot of the back of the product\n\n"
            f"_(Error at stage: {context.stage_failed})_"
        )
