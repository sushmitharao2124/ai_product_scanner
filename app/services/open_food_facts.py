"""
Open Food Facts API client for searching safer product alternatives.
No API key required — uses the public search endpoint.
"""
import httpx
from typing import List

from app.models.ingredients import SaferAlternative
from app.config import settings

OFF_SEARCH_URL = "https://world.openfoodfacts.org/cgi/search.pl"


class OpenFoodFactsClient:
    def __init__(self):
        self._headers = {"User-Agent": settings.off_user_agent}

    async def search_safer_alternatives(
        self,
        product_name: str,
        category: str,
        flagged_ingredients: List[str],
        max_results: int = 3,
    ) -> List[SaferAlternative]:
        """
        Search Open Food Facts for products in the same category that
        do NOT contain any of the flagged ingredients.
        Returns up to max_results SaferAlternative objects.
        """
        search_term = category.strip() or product_name.strip() or "organic"
        params = {
            "search_terms": search_term,
            "search_simple": 1,
            "action": "process",
            "json": 1,
            "page_size": 30,
            "fields": "product_name,brands,code,url,ingredients_text",
            "sort_by": "unique_scans_n",  # most-scanned = most popular
        }

        try:
            async with httpx.AsyncClient(
                headers=self._headers, timeout=10.0
            ) as client:
                resp = await client.get(OFF_SEARCH_URL, params=params)
                resp.raise_for_status()
                data = resp.json()
        except (httpx.HTTPError, Exception):
            return []

        products = data.get("products", [])
        alternatives: List[SaferAlternative] = []

        for product in products:
            ingredients_text = (product.get("ingredients_text") or "").lower()
            name = (product.get("product_name") or "").strip()
            brand = (product.get("brands") or "").strip()

            if not name:
                continue

            # Skip if it contains any flagged ingredient
            if any(fi in ingredients_text for fi in flagged_ingredients):
                continue

            alternatives.append(
                SaferAlternative(
                    product_name=name,
                    brand=brand,
                    barcode=product.get("code"),
                    off_url=product.get("url"),
                    reason="Does not contain the identified high-risk ingredients",
                )
            )
            if len(alternatives) >= max_results:
                break

        return alternatives
