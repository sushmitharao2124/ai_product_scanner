from pydantic import BaseModel
from typing import List, Optional
from enum import Enum


class RiskLevel(str, Enum):
    LOW = "low"
    MODERATE = "moderate"
    HIGH = "high"
    UNKNOWN = "unknown"


class IARCGroup(str, Enum):
    GROUP_1 = "Group 1"    # Carcinogenic to humans
    GROUP_2A = "Group 2A"  # Probably carcinogenic
    GROUP_2B = "Group 2B"  # Possibly carcinogenic
    GROUP_3 = "Group 3"    # Not classifiable
    NOT_LISTED = "Not listed"


class Ingredient(BaseModel):
    name: str
    normalized_name: str  # lowercase, stripped for DB lookup


class IngredientRisk(BaseModel):
    ingredient: Ingredient
    iarc_group: IARCGroup
    fda_status: Optional[str] = None
    concern_summary: str
    risk_level: RiskLevel


class SaferAlternative(BaseModel):
    product_name: str
    brand: str
    barcode: Optional[str] = None
    off_url: Optional[str] = None
    reason: str


class RiskProfile(BaseModel):
    overall_risk: RiskLevel
    flagged_ingredients: List[IngredientRisk]
    safe_ingredients: List[str]
    ingredient_count: int
