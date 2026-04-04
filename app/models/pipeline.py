from pydantic import BaseModel, Field
from typing import Optional, List
from datetime import datetime
import uuid

from app.models.ingredients import RiskProfile, SaferAlternative


class PipelineContext(BaseModel):
    """Shared state passed through all agents in sequence."""
    run_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    created_at: datetime = Field(default_factory=datetime.utcnow)

    # Input
    sender_phone: str
    media_id: str
    image_bytes: Optional[bytes] = None

    # Stage 1 — ImageAgent output
    product_name: Optional[str] = None
    product_category: Optional[str] = None
    raw_ingredients: Optional[List[str]] = None
    image_analysis_raw: Optional[str] = None

    # Stage 2 — RiskAgent output
    risk_profile: Optional[RiskProfile] = None

    # Stage 2.5 — WebSearchAgent output
    web_enriched_ingredients: List[str] = Field(default_factory=list)

    # Stage 3 — RecommendationAgent output
    alternatives: Optional[List[SaferAlternative]] = None

    # Stage 4 — FormatterAgent output
    formatted_message: Optional[str] = None

    # Error tracking
    errors: List[str] = Field(default_factory=list)
    stage_failed: Optional[str] = None

    model_config = {"arbitrary_types_allowed": True}


class ScanResult(BaseModel):
    """Final result returned from the pipeline."""
    run_id: str
    success: bool
    formatted_message: str
    product_name: Optional[str] = None
    product_category: Optional[str] = None
    risk_profile: Optional[RiskProfile] = None
    alternatives: Optional[List[SaferAlternative]] = None
    error_message: Optional[str] = None
