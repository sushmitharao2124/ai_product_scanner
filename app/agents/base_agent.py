"""
Abstract base class for all scanner pipeline agents.
Each agent receives a PipelineContext, mutates it in place, and returns it.
Errors are captured into context.errors so the pipeline can continue gracefully.
"""
import logging
from abc import ABC, abstractmethod

from app.models.pipeline import PipelineContext

logger = logging.getLogger(__name__)


class BaseAgent(ABC):
    agent_name: str = "BaseAgent"

    async def run(self, context: PipelineContext) -> PipelineContext:
        logger.info("[%s] Starting — run_id=%s", self.agent_name, context.run_id)
        try:
            context = await self._execute(context)
        except Exception as exc:
            logger.error("[%s] Failed: %s", self.agent_name, exc, exc_info=True)
            context.errors.append(f"{self.agent_name}: {exc}")
            context.stage_failed = self.agent_name
        logger.info("[%s] Completed — run_id=%s", self.agent_name, context.run_id)
        return context

    @abstractmethod
    async def _execute(self, context: PipelineContext) -> PipelineContext:
        ...
