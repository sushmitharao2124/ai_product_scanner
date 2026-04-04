#!/usr/bin/env python3
"""
CLI tool for the AI Product Safety Scanner.

Runs the full analysis pipeline on a local image file — no WhatsApp,
no server, no HTTP. Just point it at a product photo.

Usage:
    python scan.py path/to/product.jpg
    python scan.py path/to/product.png --json
"""
import argparse
import asyncio
import json
import sys
from pathlib import Path

# Ensure the project root is on the path when run directly
sys.path.insert(0, str(Path(__file__).parent))

# Minimal env check before heavy imports
from dotenv import load_dotenv
load_dotenv()

from app.database.carcinogen_db import carcinogen_db
from app.orchestrator.pipeline import ScannerPipeline
from app.services.open_food_facts import OpenFoodFactsClient
from app.services.whatsapp_client import WhatsAppClient
from app.utils.logging_config import configure_logging


def _build_pipeline() -> ScannerPipeline:
    return ScannerPipeline(
        whatsapp_client=WhatsAppClient(),  # only used for WhatsApp path; skipped here
        off_client=OpenFoodFactsClient(),
        carcinogen_db=carcinogen_db,
    )


async def _scan(image_path: Path, output_json: bool) -> None:
    image_bytes = image_path.read_bytes()

    print(f"\n🔬 Scanning: {image_path.name} ({len(image_bytes) // 1024} KB)…\n")

    pipeline = _build_pipeline()
    result = await pipeline.run_with_bytes(image_bytes)

    if output_json:
        out = {
            "run_id": result.run_id,
            "success": result.success,
            "risk_level": result.risk_profile.overall_risk.value if result.risk_profile else "unknown",
            "flagged_ingredients": [
                {
                    "name": r.ingredient.name,
                    "risk_level": r.risk_level.value,
                    "iarc_group": r.iarc_group.value,
                    "concern": r.concern_summary,
                }
                for r in (result.risk_profile.flagged_ingredients if result.risk_profile else [])
            ],
            "alternatives": [
                {"product": a.product_name, "brand": a.brand}
                for a in (result.alternatives or [])
            ],
            "error": result.error_message,
        }
        print(json.dumps(out, indent=2))
    else:
        print(result.formatted_message)
        if result.error_message:
            print(f"\n⚠️  Errors: {result.error_message}", file=sys.stderr)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Scan a product image for carcinogenic ingredients."
    )
    parser.add_argument("image", type=Path, help="Path to the product image file")
    parser.add_argument(
        "--json", action="store_true", dest="output_json",
        help="Output structured JSON instead of formatted text"
    )
    parser.add_argument(
        "--verbose", action="store_true",
        help="Enable debug logging"
    )
    args = parser.parse_args()

    configure_logging("DEBUG" if args.verbose else "WARNING")

    if not args.image.exists():
        print(f"❌ File not found: {args.image}", file=sys.stderr)
        sys.exit(1)

    if not args.image.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp", ".gif"}:
        print(f"❌ Unsupported file type: {args.image.suffix}", file=sys.stderr)
        sys.exit(1)

    asyncio.run(_scan(args.image, args.output_json))


if __name__ == "__main__":
    main()
