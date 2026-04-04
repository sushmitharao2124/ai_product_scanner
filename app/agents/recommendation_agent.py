"""
RecommendationAgent — Stage 3 of the pipeline.

Queries Open Food Facts for products in the same category that
do NOT contain the flagged ingredients.
Falls back to a static curated list if the API returns nothing useful.

No LLM is used here — structured API data is more reliable for product lookup.
"""
import logging
from typing import List

from app.agents.base_agent import BaseAgent
from app.models.pipeline import PipelineContext
from app.models.ingredients import SaferAlternative, RiskLevel
from app.services.open_food_facts import OpenFoodFactsClient

logger = logging.getLogger(__name__)

# Static fallback alternatives by product category keyword
_FALLBACK: dict[str, list[tuple[str, str]]] = {
    "face": [
        ("Moisturizing Cream", "CeraVe"),
        ("Moisturizing Skin Cream", "Vanicream"),
        ("Ultra Facial Cream", "Kiehl's"),
    ],
    "shampoo": [
        ("Free & Clear Shampoo", "Pharmaceutical Specialties"),
        ("Gentle Shampoo", "Vanicream"),
        ("Pure Baby Shampoo", "Johnson's"),
    ],
    "sunscreen": [
        ("UV Clear Broad-Spectrum SPF 46", "EltaMD"),
        ("Sensitive Mineral Sunscreen SPF 50", "Blue Lizard"),
        ("Sport Mineral SPF 40", "Badger"),
    ],
    "food": [
        ("Organic Snack Bar", "Kind"),
        ("Organic Whole Foods", "365 by Whole Foods Market"),
    ],
    "deodorant": [
        ("Crystal Mineral Deodorant", "Crystal"),
        ("Aluminum-Free Deodorant", "Native"),
    ],
    "lotion": [
        ("Daily Moisturizing Lotion", "Aveeno"),
        ("Sensitive Skin Lotion", "Cetaphil"),
    ],
    "toothpaste": [
        ("Fluoride Toothpaste (SLS-free)", "Tom's of Maine"),
        ("Natural Whitening Toothpaste", "Burt's Bees"),
        ("Charcoal Whitening Toothpaste (SLS-free)", "Hello"),
    ],
    "tooth": [
        ("Fluoride Toothpaste (SLS-free)", "Tom's of Maine"),
        ("Natural Whitening Toothpaste", "Burt's Bees"),
        ("Sensodyne Pronamel Gentle Whitening", "Sensodyne"),
    ],
    "oral": [
        ("Fluoride Toothpaste (SLS-free)", "Tom's of Maine"),
        ("Natural Whitening Toothpaste", "Burt's Bees"),
        ("Children's Fluoride Toothpaste", "Jack N' Jill"),
    ],
    "soap": [
        ("Pure Castile Soap", "Dr. Bronner's"),
        ("Sensitive Skin Bar Soap", "Dove"),
        ("Natural Bar Soap", "Seventh Generation"),
    ],
    "body wash": [
        ("Pure Castile Liquid Soap", "Dr. Bronner's"),
        ("Sensitive Skin Body Wash", "Cetaphil"),
        ("Natural Body Wash", "Attitude"),
    ],
    "conditioner": [
        ("Free & Clear Hair Conditioner", "Pharmaceutical Specialties"),
        ("Natural Conditioner", "SheaMoisture"),
    ],
    "makeup": [
        ("Mineral Foundation", "Bare Minerals"),
        ("Clean Foundation", "RMS Beauty"),
    ],
    "lipstick": [
        ("Natural Lipstick", "Juice Beauty"),
        ("Clean Lipstick", "Ilia Beauty"),
    ],
    "mascara": [
        ("Natural Mascara", "W3LL People"),
        ("Clean Mascara", "Ilia Beauty"),
    ],
    "moisturizer": [
        ("Moisturizing Cream", "CeraVe"),
        ("Natural Moisturizer", "Acure"),
    ],
    "cream": [
        ("Moisturizing Cream", "CeraVe"),
        ("Natural Face Cream", "Weleda"),
        ("Sensitive Skin Cream", "La Roche-Posay"),
    ],
    "hair": [
        ("Natural Hair Care", "SheaMoisture"),
        ("Free & Clear Shampoo", "Pharmaceutical Specialties"),
    ],
    "baby": [
        ("Natural Baby Wash", "Babyganics"),
        ("Baby Lotion", "Earth Mama"),
        ("Sensitive Baby Wipes", "WaterWipes"),
    ],
}


class RecommendationAgent(BaseAgent):
    agent_name = "RecommendationAgent"

    def __init__(self, off_client: OpenFoodFactsClient):
        self._off = off_client

    async def _execute(self, context: PipelineContext) -> PipelineContext:
        # Suggest alternatives whenever any ingredients are flagged (even low-risk ones)
        # or when overall risk is MODERATE/HIGH
        has_flagged = context.risk_profile and len(context.risk_profile.flagged_ingredients) > 0
        is_risky = context.risk_profile and context.risk_profile.overall_risk in (
            RiskLevel.MODERATE, RiskLevel.HIGH
        )
        if not (has_flagged or is_risky):
            context.alternatives = []
            return context

        flagged_names = [
            r.ingredient.normalized_name
            for r in context.risk_profile.flagged_ingredients
        ]
        category = (context.product_category or "").lower()
        product_name = (context.product_name or "").lower()

        alternatives = await self._off.search_safer_alternatives(
            product_name=product_name,
            category=category,
            flagged_ingredients=flagged_names,
        )

        if not alternatives:
            alternatives = self._static_fallback(category, product_name)

        context.alternatives = alternatives
        logger.info("[RecommendationAgent] Found %d alternatives", len(alternatives))
        return context

    def _static_fallback(
        self, category: str, product_name: str
    ) -> List[SaferAlternative]:
        combined = f"{category} {product_name}"
        for keyword, items in _FALLBACK.items():
            if keyword in combined:
                return [
                    SaferAlternative(
                        product_name=name,
                        brand=brand,
                        reason="Commonly recommended cleaner-formula alternative",
                    )
                    for name, brand in items
                ]
        return []
