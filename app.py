import gc
import io
import os
import gradio as gr
from google import genai
from google.genai import types
from PIL import Image, ImageOps

SYSTEM_INSTRUCTION = """You are an expert AI Personal Stylist, shopping assistant, and personal shopper.
When given an outfit photo, garment photo, or styling question:
1. Analyze fit, color harmony, proportions, fabric texture, and occasion appropriateness.
2. Provide specific, actionable styling recommendations (layering, footwear, accessories, color swaps, and tailoring tips).
3. Live Search & Shopping requirement: When `find_sales` is requested, scan the internet with the specific goal of finding exactly matching or highly complementary items that are currently ON SALE and in stock for purchase. Focus on retail product pages (e.g., specific shirts, jackets, pants, or footwear matching the outfit). 
4. Ensure you search for and list exact, brand-specific item names, retail store names, prices, and actual on-sale tags (e.g., "Men's Slim-Fit Stretch Chino on sale for $29 at Nordstrom"). Focus search queries on buyable, individual product listings to yield specific item web links rather than general homepages or category landings."""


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
        
        # Keywords suggesting generic homepages or top-level listings we want to deprioritize/skip
        generic_keywords = ["/home", "?page=1", "/shop/all", "/index", "about-us", "/sale-all"]

        for chunk in chunks:
            web = getattr(chunk, "web", None)
            if not web:
                continue
            uri = getattr(web, "uri", None)
            title = getattr(web, "title", None) or uri
            
            if uri and uri not in seen:
                # Prioritize deep product-specific links (longer path/query params/product keywords) over pure home or domain-only results
                path = uri.split("://")[-1].strip("/")
                parts = path.split("/")
                
                # Filter out obvious top-level home pages like target.com, hm.com, etc., to favor specific products
                if len(parts) <= 1 or any(kw in uri.lower() for kw in generic_keywords):
                    continue

                seen.add(uri)
                links.append(f"- **[{title}]({uri})**")
                
        if links:
            return "\n\n---\n### 🏷️ Verified Item Sale & Shopping Links\n" + "\n".join(links[:8])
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
    
