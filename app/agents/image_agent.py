"""
ImageAgent — Stage 1 of the pipeline.

Uses a LangChain LCEL chain backed by ChatOllama (vision model) to:
  1. Download the product image from WhatsApp.
  2. Identify the product name, category, and ingredients list.

The chain is: vision_llm | StrOutputParser | _parse_json
"""
import json
import logging
import re

from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda
import asyncio
import base64

from app.agents.base_agent import BaseAgent
from app.models.pipeline import PipelineContext
from app.services.whatsapp_client import WhatsAppClient
from app.config import settings

logger = logging.getLogger(__name__)

_VISION_PROMPT = """\
You are a product safety analyst. Carefully analyze this product image.

Extract and return ONLY a JSON object with no extra text, no markdown fences:
{
  "product_name": "<brand and product name, e.g. Neutrogena Hydro Boost Water Gel>",
  "product_category": "<category, e.g. face moisturizer, shampoo, sunscreen, snack food>",
  "ingredients": ["<ingredient 1>", "<ingredient 2>", ...]
}

Rules:
- List every individual ingredient visible on the label.
- If the ingredient list is not readable, return an empty array for "ingredients".
- If the product cannot be identified, use "Unknown Product" for product_name.
- Do NOT include any explanation or markdown. Return raw JSON only.
"""


def _parse_json_response(raw: str) -> dict:
    """Extract a JSON object from the LLM's raw response string."""
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    if match:
        try:
            return json.loads(match.group())
        except json.JSONDecodeError:
            pass
    return {
        "product_name": "Unknown Product",
        "product_category": "Unknown",
        "ingredients": [],
    }


class ImageAgent(BaseAgent):
    agent_name = "ImageAgent"

    def __init__(self, whatsapp_client: WhatsAppClient):
        self._whatsapp = whatsapp_client

        # LangChain LCEL chain: LLM → string → parsed dict
        self._llm = ChatOllama(
            model=settings.ollama_vision_model,
            base_url=settings.ollama_base_url,
            temperature=0,
        )
        self._chain = self._llm | StrOutputParser() | RunnableLambda(_parse_json_response)

    async def _execute(self, context: PipelineContext) -> PipelineContext:
        # 1. Use pre-loaded bytes if available (e.g. direct /scan API call),
        #    otherwise download from WhatsApp using the media_id.
        if context.image_bytes is None:
            context.image_bytes = await self._whatsapp.download_media(context.media_id)
        image_bytes = context.image_bytes

        # 2. Build a multimodal HumanMessage (text + base64 image)
        image_b64 = base64.b64encode(context.image_bytes).decode("utf-8")
        message = HumanMessage(
            content=[
                {"type": "text", "text": _VISION_PROMPT},
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"},
                },
            ]
        )

        # 3. Invoke the chain in a thread-pool executor (ChatOllama is sync)
        loop = asyncio.get_event_loop()
        parsed: dict = await loop.run_in_executor(
            None, self._chain.invoke, [message]
        )

        # 4. Populate context
        context.product_name = parsed.get("product_name", "Unknown Product")
        context.product_category = parsed.get("product_category", "Unknown")
        context.raw_ingredients = parsed.get("ingredients", [])

        logger.info(
            "[ImageAgent] Identified: %s | Ingredients found: %d",
            context.product_name,
            len(context.raw_ingredients or []),
        )
        return context
