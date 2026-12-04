import gc
import io
import os
import gradio as gr
from google import genai
from google.genai import types
from PIL import Image, ImageOps

# Deep modern dark theme CSS
CUSTOM_CSS = """
body {
    background-color: #0b0f19 !important;
}
.gradio-container {
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif !important;
    background: #0b0f19 !important;
}
/* Title and Header */
.app-header {
    text-align: center;
    padding: 2.5rem 1rem 1.5rem 1rem;
}
.app-header h1 {
    font-size: 2.5rem !important;
    font-weight: 800 !important;
    background: linear-gradient(135deg, #a78bfa, #8b5cf6, #3b82f6) !important;
    -webkit-background-clip: text !important;
    -webkit-text-fill-color: transparent !important;
    letter-spacing: -0.05em !important;
    margin-bottom: 0.5rem !important;
}
.app-header p {
    color: #94a3b8 !important;
    font-size: 1.1rem !important;
}
/* Premium Cards & Inputs */
.block {
    background: rgba(30, 41, 59, 0.45) !important;
    border: 1px solid rgba(148, 163, 184, 0.12) !important;
    border-radius: 16px !important;
    box-shadow: 0 4px 30px rgba(0, 0, 0, 0.4) !important;
    backdrop-filter: blur(12px) !important;
    -webkit-backdrop-filter: blur(12px) !important;
    transition: transform 0.2s, border-color 0.2s !important;
}
.block:hover {
    border-color: rgba(139, 92, 246, 0.3) !important;
}
/* Input overrides */
input[type="text"], textarea, .secondary, select {
    background: rgba(15, 23, 42, 0.6) !important;
    border: 1px solid rgba(255, 255, 255, 0.08) !important;
    border-radius: 10px !important;
    color: #f1f5f9 !important;
}
input:focus, textarea:focus, select:focus {
    border-color: #8b5cf6 !important;
    box-shadow: 0 0 0 2px rgba(139, 92, 246, 0.2) !important;
}
/* Premium Submit Button */
.primary-btn {
    background: linear-gradient(135deg, #7c3aed 0%, #3b82f6 100%) !important;
    border: none !important;
    color: #ffffff !important;
    font-weight: 700 !important;
    border-radius: 12px !important;
    box-shadow: 0 4px 15px rgba(124, 58, 237, 0.3) !important;
    transition: all 0.3s ease !important;
    cursor: pointer !important;
}
.primary-btn:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 6px 20px rgba(124, 58, 237, 0.45), 0 0 10px rgba(59, 130, 246, 0.3) !important;
}
/* Custom badges & Highlights inside Markdown */
.styling-box {
    padding: 1.25rem;
    border-radius: 12px;
}
"""

SYSTEM_INSTRUCTION = """You are an expert AI Personal Stylist, shopping assistant, and personal shopper.
When given an outfit photo, garment photo, or styling question:
1. Analyze fit, color harmony, proportions, fabric texture, and occasion appropriateness.
2. Provide specific, actionable styling recommendations (layering, footwear, accessories, color swaps, and tailoring tips) in an encouraging, modern personal consultant tone.
3. Keep advice highly structured, using bold headings, bullet points, and elegant sections like "✨ Stylist Verdict & Evaluation" or "👖 Wear & Layering Elevators".
4. Live Search & Shopping requirement: When `find_sales` is requested, search for exact, brand-specific garments or highly similar items that are currently ON SALE and in stock. You must list exact names, retailers, actual sale prices, and provide Direct clickable Links to specific e-commerce product pages (like Target, Uniqlo, J.Crew, JCPenney, Nordstrom, Macy's, Zara, etc.) rather than category homepages."""


def get_client() -> genai.Client:
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise ValueError(
            "GEMINI_API_KEY is not set. Add it in your Render Environment Variables."
        )
    return genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(timeout=35_000),
    )


def extract_grounding_links(response) -> str:
    """Extract verified product-level clickable retail and item sale links."""
    try:
        candidates = getattr(response, "candidates", None) or []
        if not candidates:
            return ""
        metadata = getattr(candidates[0], "grounding_metadata", None)
        chunks = getattr(metadata, "grounding_chunks", None) or []
        seen = set()
        links = []
        
        generic_keywords = ["/home", "?page=1", "/shop/all", "/index", "about-us", "/sale-all"]

        for chunk in chunks:
            web = getattr(chunk, "web", None)
            if not web:
                continue
            uri = getattr(web, "uri", None)
            title = getattr(web, "title", None) or uri
            
            if uri and uri not in seen:
                path = uri.split("://")[-1].strip("/")
                parts = path.split("/")
                
                if len(parts) <= 1 or any(kw in uri.lower() for kw in generic_keywords):
                    continue

                seen.add(uri)
                links.append(f"🔗 **[{title}]({uri})**")
                
        if links:
            return (
                "\n\n---\n"
                "### 🏷️ Verified Sale Matches & Shopping Links\n"
                "Here are direct, exact-match shopping links currently available online:\n\n"
                + "\n".join(links[:8])
            )
    except Exception:
        pass
    return ""


def style_consultation(
    image_path: str, occasion: str, budget: str, find_sales: bool, notes: str
):
    if not image_path and not (notes and notes.strip()):
        return "Please upload an outfit/garment photo or describe what you're styling."

    try:
        client = get_client()
    except ValueError as exc:
        return f"⚠️ Configuration error: {exc}"

    prompt_parts = [
        f"Occasion: {occasion or 'Everyday casual'}",
        f"Budget preference: {budget or 'Flexible'}",
    ]
    if notes and notes.strip():
        prompt_parts.append(f"User notes & goals: {notes.strip()}")
    else:
        prompt_parts.append(
            "Please evaluate this outfit and suggest elevated styling options."
        )

    if find_sales:
        prompt_parts.append(
            "SHOPPING REQUEST: Search Google for the exact or highly similar garments you suggest above. "
            "You MUST seek actual specific items on sale from retail stores (e.g. Nordstrom, J.Crew, Macy's, "
            "Uniqlo, Target, Zara, etc.) to purchase, prioritizing actual direct product pages. "
            "Provide the retailer, exact name of the garment, and its sale price in your text."
        )

    contents = ["\n".join(prompt_parts)]
    if image_path:
        try:
            with Image.open(image_path) as img:
                img = ImageOps.exif_transpose(img).convert("RGB")
                img.thumbnail((640, 640))
                buf = io.BytesIO()
                img.save(buf, format="JPEG", quality=75)
                image_bytes = buf.getvalue()
            contents.append(
                types.Part.from_bytes(data=image_bytes, mime_type="image/jpeg")
            )
        finally:
            try:
                os.remove(image_path)
            except OSError:
                pass
            gc.collect()

    tools = [types.Tool(google_search=types.GoogleSearch())] if find_sales else None

    fallback_warning = ""
    try:
        response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_INSTRUCTION,
                temperature=0.7,
                tools=tools,
            ),
        )
    except Exception as exc:
        if find_sales and ("429" in str(exc) or "RESOURCE_EXHAUSTED" in str(exc)):
            fallback_warning = (
                "⚠️ **Live Shopping Error:** Scan search is temporarily unavailable (Exceeded search rate limit on the free Gemini tier).\n"
                "To resolve this, uncheck 'Scan the web for matching items' to avoid search rate limits, or try again later. "
                "Retrieving standard styling advice instead:\n\n"
            )
            try:
                response = client.models.generate_content(
                    model="gemini-3.5-flash-lite",
                    contents=contents,
                    config=types.GenerateContentConfig(
                        system_instruction=SYSTEM_INSTRUCTION,
                        temperature=0.7,
                        tools=None,
                    ),
                )
            except Exception as retry_exc:
                return f"⚠️ Error generating fallback styling advice: {retry_exc}"
        else:
            return f"⚠️ Error generating styling advice: {exc}"
    finally:
        gc.collect()

    try:
        text = response.text or "No styling feedback was returned. Please try again."
        links_md = extract_grounding_links(response) if (find_sales and not fallback_warning) else ""
        return f"<div class='styling-box'>{fallback_warning}{text}{links_md}</div>"
    except Exception as exc:
        return f"⚠️ Error rendering feedback: {exc}"


# Construct UI using custom modern dark Cyber theme
with gr.Blocks(title="AI Personal Stylist & Deal Finder", css=CUSTOM_CSS, theme=gr.themes.Default()) as demo:
    
    with gr.Div(elem_classes=["app-header"]):
        gr.Markdown(
            """
            # 👔 AI Personal Stylist & Deal Finder
            Upload a photo of an outfit or single garment—or describe what's in your closet—for tailored outfit feedback and live sale matches.
            """
        )

    with gr.Row():
        with gr.Column(scale=1):
            image_input = gr.Image(
                label="Upload Outfit or Garment Photo (Optional)",
                type="filepath",
            )
            occasion_input = gr.Dropdown(
                choices=[
                    "Everyday Casual",
                    "Smart Casual / Date Night",
                    "Business / Office",
                    "Formal / Wedding Guest",
                    "Travel / Weekend Trip",
                ],
                value="Smart Casual / Date Night",
                label="Occasion",
            )
            budget_input = gr.Radio(
                choices=[
                    "Use What I Own",
                    "Budget-Friendly",
                    "Mid-Range",
                    "Investment Pieces",
                ],
                value="Budget-Friendly",
                label="Shopping / Wardrobe Preference",
            )
            find_sales_input = gr.Checkbox(
                label="🏷️ Scan the web for matching items on sale",
                value=True,
            )
            notes_input = gr.Textbox(
                label="Style Notes, Size, Weather, or Questions",
                placeholder="e.g., Looking for a tan chore jacket or clean sneakers on sale to match these pants",
                lines=3,
            )
            submit_btn = gr.Button("Get Styling Advice & Deals", variant="primary", elem_classes=["primary-btn"])

        with gr.Column(scale=1):
            output_box = gr.HTML(
                label="Stylist Recommendations & Deals",
                value="<div class='styling-box' style='color:#94a3b8; font-style:italic;'>Your personalized outfit breakdown, sale picks, and purchase links will appear here.</div>",
            )

    submit_btn.click(
        fn=style_consultation,
        inputs=[
            image_input,
            occasion_input,
            budget_input,
            find_sales_input,
            notes_input,
        ],
        outputs=output_box,
        queue=False,
    )


if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=int(os.environ.get("PORT", 7860)),
        ssr_mode=False,
        max_threads=2,
        max_file_size="50mb",
    )
    
