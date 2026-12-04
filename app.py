import os
import json
import urllib.parse
import gradio as gr
from PIL import Image
from google import genai
from google.genai import types
from typing_extensions import TypedDict

client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))

OutfitAnalysis = TypedDict(
    "OutfitAnalysis",
    {
        "garments": list[str],
        "colors": list[str],
        "fit_style": str,
        "aesthetic": str,
    },
)

OutfitIdea = TypedDict(
    "OutfitIdea",
    {
        "outfit_name": str,
        "occasion": str,
        "estimated_total": str,
        "items": list[str],
        "why_it_fits": str,
    },
)

Lookbook = TypedDict("Lookbook", {"outfits": list[OutfitIdea]})


def extract_style_dna(image_paths: list[str]) -> str:
    """Analyze uploaded wardrobe/outfit images and synthesize a unified Style DNA profile."""
    if not image_paths:
        return "Please upload at least one outfit photo to build your Style DNA."

    vision_cfg = types.GenerateContentConfig(
        response_mime_type="application/json",
        response_schema=OutfitAnalysis,
        temperature=0.2,
    )

    analyzed_outfits = []
    for path in image_paths:
        img = Image.open(path).convert("RGB")
        img.thumbnail((1024, 1024))
        res = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=[img, "Analyze the main person's outfit."],
            config=vision_cfg,
        )
        analyzed_outfits.append(json.loads(res.text))

    summary_prompt = (
        f"Based on these {len(analyzed_outfits)} analyzed outfits, write a concise "
        f"4-bullet 'Style DNA' profile summarizing this person's favorite garments, "
        f"go-to color palette, preferred fit, and overall style vibe:\n"
        f"{json.dumps(analyzed_outfits)}"
    )
    profile_res = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=summary_prompt,
    )
    return profile_res.text


def generate_styled_outfits(style_dna: str, occasion: str, max_budget: int, notes: str) -> str:
    """Generate 3 shoppable outfits constrained by Style DNA, occasion, and budget."""
    if not style_dna or "Please upload" in style_dna:
        return "<p style='color:#f87171;'>Step 1 required: Upload photos and click 'Analyze Style DNA' first.</p>"

    lookbook_cfg = types.GenerateContentConfig(
        response_mime_type="application/json",
        response_schema=Lookbook,
        temperature=0.5,
    )

    prompt = (
        f"Using this Style DNA:\n{style_dna}\n\n"
        f"Create 3 brand-new, cohesive outfits tailored for the occasion: '{occasion}'. "
        f"Keep the total cost of each complete 4-piece outfit under ${max_budget} USD. "
        f"Extra user preferences: '{notes}'. Do not repeat exact items already owned. "
        f"For each outfit, include an estimated_total (e.g. '$210') and list 4 specific, "
        f"retail-searchable items with realistic price-tier brands or materials."
    )

    res = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt,
        config=lookbook_cfg,
    )
    data = json.loads(res.text)

    cards = []
    for outfit in data["outfits"]:
        shop_items = "".join(
            f"<li><a href='https://www.google.com/search?tbm=shop&q={urllib.parse.quote_plus(item)}' "
            f"target='_blank' style='color:#60a5fa;'>{item}</a></li>"
            for item in outfit["items"]
        )
        cards.append(
            f"<div style='border:1px solid #444;padding:14px;margin:10px 0;border-radius:10px;"
            f"background:#1e1e1e;color:#f3f4f6;'>"
            f"<h3>{outfit['outfit_name']} <span style='color:#34d399;font-size:0.9em;'>({outfit['estimated_total']})</span></h3>"
            f"<p style='color:#9ca3af;'><i>{outfit['why_it_fits']}</i></p>"
            f"<ul>{shop_items}</ul>"
            f"</div>"
        )
    return "".join(cards)


with gr.Blocks(title="AI Personal Stylist") as demo:
    gr.Markdown("# AI Personal Stylist")
    gr.Markdown("Upload outfit photos to extract your **Style DNA**, then generate budget-aware, shoppable recommendations.")

    with gr.Row():
        with gr.Column(scale=1):
            photos_input = gr.File(file_count="multiple", file_types=["image"], label="1. Upload Outfit Photos")
            analyze_btn = gr.Button("Analyze Style DNA", variant="secondary")
            dna_output = gr.Textbox(lines=6, label="Synthesized Style DNA", interactive=True)

        with gr.Column(scale=1):
            occ_input = gr.Dropdown(
                [
                    "Smart Casual Dinner",
                    "Cold Mountain Evening",
                    "Weekend Coffee Run",
                    "Outdoor Casual / Hiking-Inspired",
                    "Travel / Flight Comfort",
                    "Business Casual Office",
                ],
                value="Smart Casual Dinner",
                label="2. Occasion",
            )
            bud_input = gr.Slider(minimum=100, maximum=1000, step=25, value=300, label="Max Budget per Complete Outfit ($ USD)")
            notes_input = gr.Textbox(placeholder="e.g., waterproof boots, no wool, earth tones only...", label="Optional Notes")
            gen_btn = gr.Button("Generate Shoppable Outfits", variant="primary")

    outfits_html = gr.HTML(label="Recommended Outfits")

    analyze_btn.click(fn=extract_style_dna, inputs=photos_input, outputs=dna_output)
    gen_btn.click(fn=generate_styled_outfits, inputs=[dna_output, occ_input, bud_input, notes_input], outputs=outfits_html)

if __name__ == "__main__":
    if __name__ == "__main__":
    demo.launch(if __name__ == "__main__":
    demo.launch(
        theme=gr.themes.Soft(),
        server_name="0.0.0.0",
        server_port=int(os.environ.get("PORT", 7860)),
    )
))
(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", 7860)))
    
  
