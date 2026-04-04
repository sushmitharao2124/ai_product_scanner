#!/usr/bin/env python3
"""
Gradio web UI for the AI Product Safety Scanner.

Provides a drag-and-drop image upload interface with a formatted safety report.
No WhatsApp, no ngrok, no Meta account needed.

Usage:
    python ui.py
    # then open http://localhost:7860 in your browser

Install extra dependency if needed:
    pip install gradio
"""
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from dotenv import load_dotenv
load_dotenv()

try:
    import gradio as gr
except Exception as e:
    print(f"Failed to import gradio: {e}")
    print("Try:  pip install 'gradio>=4.44' 'huggingface-hub<1.0'")
    sys.exit(1)

# Register AVIF support with Pillow (also adds HEIC/HEIF on supported platforms)
try:
    import pillow_avif  # noqa: F401
except ImportError:
    pass

from app.database.carcinogen_db import carcinogen_db
from app.models.ingredients import RiskLevel
from app.orchestrator.pipeline import ScannerPipeline
from app.services.open_food_facts import OpenFoodFactsClient
from app.services.whatsapp_client import WhatsAppClient
from app.utils.logging_config import configure_logging

configure_logging("WARNING")

# Build once; reused across all Gradio requests
_pipeline = ScannerPipeline(
    whatsapp_client=WhatsAppClient(),
    off_client=OpenFoodFactsClient(),
    carcinogen_db=carcinogen_db,
)

_RISK_COLOURS = {
    RiskLevel.LOW: "#2ecc71",
    RiskLevel.MODERATE: "#f39c12",
    RiskLevel.HIGH: "#e74c3c",
    RiskLevel.UNKNOWN: "#95a5a6",
}


def _risk_badge(level: RiskLevel) -> str:
    colour = _RISK_COLOURS.get(level, "#95a5a6")
    label = level.value.upper()
    return f'<span style="background:{colour};color:white;padding:3px 10px;border-radius:12px;font-weight:bold">{label}</span>'


async def _analyse(file_info) -> tuple[str, str]:
    """Called by Gradio on each image upload. Returns (summary_html, raw_text)."""
    if file_info is None:
        return "<p>Please upload an image.</p>", ""

    # gr.File returns a dict with a "name" key containing the temp filepath
    image_path = file_info["name"] if isinstance(file_info, dict) else file_info

    # Convert any format (AVIF, HEIC, WebP, PNG, etc.) to JPEG bytes
    # so the vision model always receives a widely-supported format.
    from PIL import Image
    import io
    with Image.open(image_path) as img:
        img = img.convert("RGB")
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=90)
        image_bytes = buf.getvalue()

    result = await _pipeline.run_with_bytes(image_bytes)

    rp = result.risk_profile
    product_name = result.product_name or "Unknown Product"
    no_ingredients = not rp or rp.ingredient_count == 0

    # ── No ingredients detected — show guidance ─────────────────────────────
    if no_ingredients:
        html = f"""
        <div style="font-family:sans-serif;padding:12px">
          <h2>🔍 {product_name}</h2>
          <div style="background:#fff3cd;border:1px solid #ffc107;border-radius:8px;padding:16px;margin-top:12px">
            <h3 style="margin:0 0 8px">⚠️ No ingredient list detected</h3>
            <p style="margin:0">
              The image appears to show the <b>front</b> of the product.<br><br>
              For a full safety analysis, please upload a photo of the
              <b>back or side of the product</b> showing the <b>ingredients list</b>.
            </p>
          </div>
        </div>
        """
        return html, result.formatted_message

    risk_level = rp.overall_risk
    # ── HTML summary panel ──────────────────────────────────────────────────
    badge = _risk_badge(risk_level)

    flagged_rows = ""
    for fi in (rp.flagged_ingredients if rp else []):
        flagged_rows += (
            f"<tr>"
            f"<td><b>{fi.ingredient.name}</b></td>"
            f"<td>{fi.iarc_group.value}</td>"
            f"<td>{fi.concern_summary}</td>"
            f"</tr>"
        )

    flagged_table = (
        f"""
        <table style="width:100%;border-collapse:collapse;margin-top:8px">
          <thead>
            <tr style="background:#f0f0f0">
              <th style="text-align:left;padding:6px">Ingredient</th>
              <th style="text-align:left;padding:6px">IARC Group</th>
              <th style="text-align:left;padding:6px">Concern</th>
            </tr>
          </thead>
          <tbody>{flagged_rows}</tbody>
        </table>
        """
        if flagged_rows
        else "<p style='color:#2ecc71'>✅ No flagged ingredients found in local database.</p>"
    )

    alt_items = "".join(
        f"<li><b>{a.brand}</b> {a.product_name} — <i>{a.reason}</i></li>"
        for a in (result.alternatives or [])[:3]
    )
    alt_block = (
        f"<ul style='margin:4px 0'>{alt_items}</ul>"
        if alt_items
        else "<p style='color:#888'>No alternatives found.</p>"
    )

    html = f"""
    <div style="font-family:sans-serif;padding:12px">
      <h2>🔍 {product_name}</h2>
      <p><b>Risk Level:</b> {badge}</p>

      <h3>⚗️ Ingredients of Concern</h3>
      {flagged_table}

      <h3>✅ Safer Alternatives</h3>
      {alt_block}

      <hr style="margin:16px 0">
      <p style="color:#888;font-size:12px">
        ⚠️ For informational purposes only. Not medical advice.
      </p>
    </div>
    """

    return html, result.formatted_message


def _sync_analyse(file_info):
    """Sync wrapper so Gradio can call the async function."""
    return asyncio.run(_analyse(file_info))


# ── Gradio interface ────────────────────────────────────────────────────────
with gr.Blocks(title="AI Product Safety Scanner", theme=gr.themes.Soft()) as demo:
    gr.Markdown(
        """
        # 🧪 AI Product Safety Scanner
        Upload a photo of any product's **ingredient label** to check for
        potential carcinogens and get safer alternatives.
        """
    )

    with gr.Row():
        with gr.Column(scale=1):
            # Use gr.File instead of gr.Image so Gradio doesn't pre-process
            # the upload with PIL (which crashes on AVIF/HEIC formats).
            # Our _analyse() handles the conversion itself.
            image_input = gr.File(
                label="Product Image (JPG, PNG, AVIF, WebP, HEIC…)",
                file_types=["image"],
            )
            scan_btn = gr.Button("🔬 Scan Product", variant="primary")

        with gr.Column(scale=2):
            html_output = gr.HTML(label="Safety Report")

    with gr.Accordion("Raw text output", open=False):
        text_output = gr.Textbox(label="Formatted message", lines=12)

    scan_btn.click(
        fn=_sync_analyse,
        inputs=image_input,
        outputs=[html_output, text_output],
        api_name=False,  # disables API introspection that crashes on Pydantic v2 schemas
    )

    gr.Examples(
        examples=[],  # add paths to sample images here for quick demos
        inputs=image_input,
    )

if __name__ == "__main__":
    demo.launch(server_port=7860, server_name="127.0.0.1", show_error=True)
