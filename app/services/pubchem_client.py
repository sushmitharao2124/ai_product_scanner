"""
PubChem REST API client.

Two-step lookup per ingredient:
  1. Resolve compound name → PubChem CID  (PUG REST)
  2. Fetch the Carcinogenicity / Toxicology section  (PUG View)

Both endpoints are public and require no API key.
Rate limit: 5 requests/second — enforced by limiting how many ingredients
WebSearchAgent will look up per pipeline run (MAX_LOOKUPS).
"""
import logging
from typing import Optional

import httpx

logger = logging.getLogger(__name__)

_PUG_BASE = "https://pubchem.ncbi.nlm.nih.gov/rest/pug"
_PUG_VIEW_BASE = "https://pubchem.ncbi.nlm.nih.gov/rest/pug_view"

# Sections to request from PUG View (tried in order; first non-empty wins)
_SAFETY_HEADINGS = ["Carcinogenicity", "Toxicological Information", "Health Hazard"]


class PubChemClient:
    def __init__(self, timeout: float = 8.0):
        self._timeout = timeout

    async def fetch_safety_summary(self, ingredient_name: str) -> Optional[str]:
        """
        Return a plain-text safety/carcinogenicity summary for an ingredient,
        or None if the compound is unknown or no safety data is available.
        """
        cid = await self._resolve_cid(ingredient_name)
        if cid is None:
            logger.debug("[PubChem] No CID found for '%s'", ingredient_name)
            return None

        for heading in _SAFETY_HEADINGS:
            text = await self._fetch_section(cid, heading)
            if text:
                logger.debug(
                    "[PubChem] Got '%s' section for '%s' (CID %s)",
                    heading, ingredient_name, cid,
                )
                return text

        logger.debug("[PubChem] No safety section found for CID %s ('%s')", cid, ingredient_name)
        return None

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    async def _resolve_cid(self, name: str) -> Optional[str]:
        """Look up the PubChem CID for a compound name."""
        url = f"{_PUG_BASE}/compound/name/{httpx.URL(name)}/cids/JSON"
        try:
            async with httpx.AsyncClient(timeout=self._timeout) as client:
                resp = await client.get(url)
                if resp.status_code in (400, 404):
                    return None
                resp.raise_for_status()
                data = resp.json()
                cids = data.get("IdentifierList", {}).get("CID", [])
                return str(cids[0]) if cids else None
        except Exception as exc:
            logger.debug("[PubChem] CID lookup failed for '%s': %s", name, exc)
            return None

    async def _fetch_section(self, cid: str, heading: str) -> Optional[str]:
        """
        Fetch a specific PUG View section for a CID.
        Returns extracted plain text or None.
        """
        url = f"{_PUG_VIEW_BASE}/data/compound/{cid}/JSON"
        params = {"heading": heading}
        try:
            async with httpx.AsyncClient(timeout=self._timeout) as client:
                resp = await client.get(url, params=params)
                # 404 = compound exists but section not present
                # 400 = section heading not found for this compound (PubChem's way of saying "no data")
                if resp.status_code in (400, 404):
                    return None
                resp.raise_for_status()
                return _extract_text(resp.json())
        except Exception as exc:
            logger.debug(
                "[PubChem] Section '%s' fetch failed for CID %s: %s", heading, cid, exc
            )
            return None


def _extract_text(pug_view_json: dict) -> Optional[str]:
    """
    Recursively walk PUG View JSON and collect all StringWithMarkup values
    into a single plain-text string (max ~1500 chars to keep LLM prompt short).
    """
    texts: list[str] = []
    _walk(pug_view_json, texts)
    combined = " ".join(texts).strip()
    return combined[:1500] if combined else None


def _walk(node: any, out: list[str]) -> None:
    if isinstance(node, dict):
        # PUG View stores text in StringWithMarkup → String
        if "StringWithMarkup" in node:
            for item in node["StringWithMarkup"]:
                s = item.get("String", "").strip()
                if s:
                    out.append(s)
        else:
            for v in node.values():
                _walk(v, out)
    elif isinstance(node, list):
        for item in node:
            _walk(item, out)
