import os
import gradio as gr
from google import genai
from google.genai import types
from PIL import Image

SYSTEM_INSTRUCTION = """You are an expert AI Personal Stylist and wardrobe consultant.
When given an outfit photo, garment photo, or styling question:
1. Analyze fit, color harmony, proportions, fabric texture, and occasion appropriateness.
2. Provide specific, actionable styling recommendations (layering, footwear, accessories, color swaps, and tailoring tips).
3. Keep advice encouraging, concise, and practical."""


def get_client() -> genai.Client:
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise ValueError(
            "GEMINI_API_KEY is not set. Add it in your Render Environment Variables."
        )
    return genai.Client(api_key=api_key)


def style_consultation(image, occasion: str, budget: str, notes: str):
    if image is None and not (notes and notes.strip()):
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

    contents = ["\n".join(prompt_parts)]
    if image is not None:
        pil_img = Image.fromarray(image) if not isinstance(image, Image.Image) else image
        contents.append(pil_img)

    try:
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_INSTRUCTION,
                temperature=0.7,
            ),
        )
        return response.text or "No

