"""
Local carcinogen database loaded from data/carcinogens.json at startup.
Provides fast name-based lookups with partial matching fallback.
"""
import json
from pathlib import Path
from typing import List, Optional

from app.models.ingredients import Ingredient, IngredientRisk, IARCGroup, RiskLevel

_DB_PATH = Path(__file__).parent.parent.parent / "data" / "carcinogens.json"


class CarcinogenDatabase:
    def __init__(self, db_path: Path = _DB_PATH):
        with open(db_path, "r") as f:
            raw = json.load(f)

        # Build flat lookup: normalized name string -> record dict
        self._index: dict[str, dict] = {}
        self._all_records: list[dict] = raw["ingredients"]

        for record in self._all_records:
            for name in record["names"]:
                self._index[name.lower().strip()] = record

    def lookup(self, ingredient_name: str) -> Optional[IngredientRisk]:
        """
        Look up an ingredient by name.
        Tries exact match first, then substring containment scan.
        Returns None if not found.
        """
        normalized = ingredient_name.lower().strip()

        record = self._index.get(normalized)

        if not record:
            # Partial match: known name must be at least 5 chars to avoid
            # false positives (e.g. "ota" matching inside unrelated words).
            # Match only on word boundaries using space-split tokens.
            norm_tokens = set(normalized.split())
            for known_name, rec in self._index.items():
                if len(known_name) < 5:
                    continue
                known_tokens = set(known_name.split())
                # Accept if all tokens of the known name appear in the ingredient
                # OR all tokens of the ingredient appear in the known name
                if known_tokens.issubset(norm_tokens) or norm_tokens.issubset(known_tokens):
                    record = rec
                    break

        if not record:
            return None

        return IngredientRisk(
            ingredient=Ingredient(name=ingredient_name, normalized_name=normalized),
            iarc_group=IARCGroup(record["iarc_group"]),
            fda_status=record.get("fda_status"),
            concern_summary=record["concern_summary"],
            risk_level=RiskLevel(record["risk_level"]),
        )

    def batch_lookup(self, ingredients: List[str]) -> List[IngredientRisk]:
        """Look up a list of ingredients, returning only those that matched."""
        results = []
        for name in ingredients:
            risk = self.lookup(name)
            if risk:
                results.append(risk)
        return results

    @property
    def total_entries(self) -> int:
        return len(self._all_records)


# Module-level singleton — loaded once at process start
carcinogen_db = CarcinogenDatabase()
