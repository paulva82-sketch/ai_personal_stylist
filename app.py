import gc
import io
import os
import gradio as gr
from google import genai
from google.genai import types
from PIL import Image, ImageOps

SYSTEM_INSTRUCTION = """You are an expert AI Personal Stylist and personal shopper.
When given an outfit photo, garment photo, or styling question:
1. Analyze fit, color harmony, proportions, fabric texture, and occasion appropriateness.
2. Provide specific, actionable styling recommendations (layering, footwear, accessories, color swaps, and tailoring tips).
3. When live web search is enabled, search the internet for matching or complementary clothing items currently ON SALE or discounted from reputable retailers. List exact item names, retailers, and current sale prices when found.
4. Keep advice encouraging, concise, and practical."""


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
    """Extract verified clickable retailer/product links from Google Search Grounding."""
    try:
        candidates = getattr(response, "candidates", None) or []
        if not candidates:
            return ""
        metadata = getattr(candidates[0], "grounding_metadata", None)
        chunks = getattr(metadata, "grounding_chunks", None) or []
        seen = set()
        links = []
        for chunk in chunks:
            web = getattr(chunk, "web", None)
            uri = getattr(web, "uri", None)
            title = getattr(web, "title", None) or uri
            if uri and uri not in seen:
                seen.add(uri)
                links.append(f"- [{title}]({uri})")
        if links:
            return "\n\n---\n### 🏷️ Verified Sale & Shopping Links\n" + "\n".join(links[:8])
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
            "SHOPPING REQUEST: Search the web for matching or complementary garments currently ON SALE "
            f"that fit a '{budget}' preference. Include specific brand/item names, stores, and sale prices."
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

    # Try live grounding with fallback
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
        # Check if rate limit was exceeded
        if find_sales and ("429" in str(exc) or "RESOURCE_EXHAUSTED" in str(exc)):
            fallback_warning = (
                "⚠️ **Live Shopping Error:** Scan search is temporarily unavailable (Exceeded search rate limit on the free Gemini tier).\n"
                "To resolve this, uncheck 'Scan the web for matching items' to avoid search rate limits, or try again later. "
                "Retrieving standard styling advice instead:\n\n"
            )
            # Re-try without search grounding to prevent UI lockup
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
        return fallback_warning + text + links_md
    except Exception as exc:
        return f"⚠️ Error rendering feedback: {exc}"


with gr.Blocks(title="AI Personal Stylist", analytics_enabled=False) as demo:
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
            submit_btn = gr.Button("Get Styling Advice & Deals", variant="primary")

        with gr.Column(scale=1):
            output_box = gr.Markdown(
                label="Stylist Recommendations & Deals",
                value="*Your personalized outfit breakdown, sale picks, and purchase links will appear here.*",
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
        theme=gr.themes.Soft(),
        server_name="0.0.0.0",
        server_port=int(os.environ.get("PORT", 7860)),
        ssr_mode=False,
        max_threads=2,
        max_file_size="5mb",
    )
    
