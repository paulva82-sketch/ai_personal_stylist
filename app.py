import gc
import io
import os
import streamlit as st
from google import genai
from google.genai import types
from PIL import Image, ImageOps

# Custom Page Configuration & Style Injection
st.set_page_config(
    page_title="AI Personal Stylist & Deal Finder",
    page_icon="👔",
    layout="wide",
)

# Elegant custom styling injections for darker, polished appearance
st.markdown(
    """
    <style>
    /* Premium background, glassmorphism, and accent colors */
    .stApp {
        background-color: #0b0f19;
        color: #f1f5f9;
    }
    h1 {
        background: linear-gradient(135deg, #a78bfa, #8b5cf6, #3b82f6) !important;
        -webkit-background-clip: text !important;
        -webkit-text-fill-color: transparent !important;
        font-weight: 800 !important;
        letter-spacing: -0.04em !important;
    }
    .stButton>button {
        background: linear-gradient(135deg, #7c3aed 0%, #3b82f6 100%) !important;
        color: #ffffff !important;
        border: none !important;
        border-radius: 12px !important;
        padding: 0.6rem 2rem !important;
        font-weight: 700 !important;
        box-shadow: 0 4px 15px rgba(124, 58, 237, 0.3) !important;
        width: 100% !important;
    }
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(124, 58, 237, 0.45), 0 0 10px rgba(59, 130, 246, 0.3) !important;
    }
    div[data-testid="stBlock"] {
        background: rgba(30, 41, 59, 0.45) !important;
        border: 1px solid rgba(148, 163, 184, 0.12) !important;
        border-radius: 16px !important;
        padding: 1.5rem !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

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
            "GEMINI_API_KEY is not set. Go to Settings on Streamlit to add your GEMINI_API_KEY."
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


# Streamlit Layout UI
st.write(
    """
    <div class="app-header">
        <h1>👔 AI Personal Stylist & Deal Finder</h1>
        <p>Upload any size outfit or garment photo—or describe what's in your closet—for tailored feedback and live sale matches.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

col1, col2 = st.columns([1, 1], gap="large")

with col1:
    st.subheader("Your Input & Photo")
    uploaded_file = st.file_uploader(
        "Upload Outfit or Garment Photo", 
        type=["jpg", "jpeg", "png", "webp", "heic"]
    )
    
    occasion = st.selectbox(
        "Occasion",
        [
            "Everyday Casual",
            "Smart Casual / Date Night",
            "Business / Office",
            "Formal / Wedding Guest",
            "Travel / Weekend Trip",
        ],
        index=1,
    )
    
    budget = st.radio(
        "Shopping / Wardrobe Preference",
        ["Use What I Own", "Budget-Friendly", "Mid-Range", "Investment Pieces"],
        index=1,
    )
    
    find_sales = st.checkbox(
        "🏷️ Scan the web for matching items on sale", 
        value=True
    )
    
    notes = st.text_area(
        "Style Notes, Size, Weather, or Questions",
        placeholder="e.g., Looking for a tan chore jacket or clean sneakers on sale to match...",
        height=100,
    )
    
    submit_btn = st.button("Get Styling Advice & Deals")

with col2:
    st.subheader("Stylist Recommendations & Deals")
    
    if submit_btn:
        if not uploaded_file and not (notes and notes.strip()):
            st.warning("Please upload an outfit/garment photo or describe what you're styling.")
        else:
            with st.spinner("🔄 Deeply analyzing your style & checking live sales..."):
                try:
                    client = get_client()
                except ValueError as exc:
                    st.error(str(exc))
                    st.stop()
                    
                prompt_parts = [
                    f"Occasion: {occasion}",
                    f"Budget preference: {budget}",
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
                
                # Load and process massive uploads directly on client side via PIL
                if uploaded_file:
                    try:
                        img_data = uploaded_file.read()
                        img = Image.open(io.BytesIO(img_data))
                        img = ImageOps.exif_transpose(img).convert("RGB")
                        img.thumbnail((640, 640))
                        
                        buf = io.BytesIO()
                        img.save(buf, format="JPEG", quality=75)
                        image_bytes = buf.getvalue()
                        
                        contents.append(
                            types.Part.from_bytes(data=image_bytes, mime_type="image/jpeg")
                        )
                    except Exception as img_err:
                        st.error(f"Failed to process image: {img_err}")
                    finally:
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
                            "To resolve this, uncheck 'Scan the web' to avoid search rate limits, or try again later. "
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
                            st.error(f"Fallback advice failure: {retry_exc}")
                            st.stop()
                    else:
                        st.error(f"API Error: {exc}")
                        st.stop()
                finally:
                    gc.collect()

                text = response.text or "No styling feedback was returned. Please try again."
                links_md = extract_grounding_links(response) if (find_sales and not fallback_warning) else ""
                
                st.markdown(
                    f"<div class='styling-box'>{fallback_warning}{text}{links_md}</div>",
                    unsafe_allow_html=True,
                )
    else:
        st.write("*Your personalized outfit breakdown, sale picks, and purchase links will appear here.*")
