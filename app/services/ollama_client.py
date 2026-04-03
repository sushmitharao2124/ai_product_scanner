"""
LangChain-based Ollama client.
Uses ChatOllama for both vision and text inference.
"""
import base64
import asyncio
from typing import Optional

from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage
from langchain_core.output_parsers import StrOutputParser

from app.config import settings


class OllamaClient:
    """
    Thin wrapper around LangChain's ChatOllama.
    Provides async helpers for vision (image + text prompt) and plain text calls.
    ChatOllama is synchronous; we run it in a thread-pool executor to keep
    the FastAPI event loop unblocked.
    """

    def __init__(self):
        self._vision_llm = ChatOllama(
            model=settings.ollama_vision_model,
            base_url=settings.ollama_base_url,
            temperature=0,            # deterministic output for parsing
        )
        self._text_llm = ChatOllama(
            model=settings.ollama_text_model,
            base_url=settings.ollama_base_url,
            temperature=0.3,
        )
        self._str_parser = StrOutputParser()

    # ------------------------------------------------------------------
    # Vision inference
    # ------------------------------------------------------------------

    async def generate_with_image(self, prompt: str, image_bytes: bytes) -> str:
        """
        Send a prompt + raw image bytes to the vision model.
        Returns the model's text response.
        """
        image_b64 = base64.b64encode(image_bytes).decode("utf-8")
        message = HumanMessage(
            content=[
                {"type": "text", "text": prompt},
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"},
                },
            ]
        )
        chain = self._vision_llm | self._str_parser
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, chain.invoke, [message])

    # ------------------------------------------------------------------
    # Text inference
    # ------------------------------------------------------------------

    async def generate_text(self, prompt: str) -> str:
        """Send a plain text prompt to the text model. Returns the response string."""
        chain = self._text_llm | self._str_parser
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, chain.invoke, prompt)

    # ------------------------------------------------------------------
    # Structured output helpers (returns parsed dict via JSON output parser)
    # ------------------------------------------------------------------

    async def generate_structured(self, prompt: str, image_bytes: Optional[bytes] = None) -> str:
        """
        Like generate_with_image but always returns raw string for the caller
        to parse. Keeps JSON extraction logic in the agent, not here.
        """
        if image_bytes:
            return await self.generate_with_image(prompt, image_bytes)
        return await self.generate_text(prompt)
