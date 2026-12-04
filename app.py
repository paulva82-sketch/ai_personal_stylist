import os
import gc
import gradio as gr
from google import genai
from google.genai import types
from PIL import Image, ImageOps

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


def style_consultation(image_path: str, occasion: str, budget: str, notes: str):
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

    contents = ["\n".join(prompt_parts)]
    if image_path:
        with Image.open(image_path) as img:
            img = ImageOps.exif_transpose(img).convert("RGB")
            img.thumbnail((800, 800))
            contents.append(img.copy())

    try:
        response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_INSTRUCTION,
                temperature=0.7,
            ),
        )
        return response.text or "No styling feedback was returned. Please try again."
    except Exception as exc:
        return f"⚠️ Error generating styling advice: {exc}"
    finally:
        gc.collect()


with gr.Blocks(title="AI Personal Stylist") as demo:
    gr.Markdown(
        """
        # 👔 AI Personal Stylist
        Upload a photo of an outfit or single garment—or describe what's in your closet—for tailored outfit feedback and styling ideas.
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
                choices=["Use What I Own", "Budget-Friendly", "Mid-Range", "Investment Pieces"],
                value="Use What I Own",
                label="Shopping / Wardrobe Preference",
            )
            notes_input = gr.Textbox(
                label="Style Notes, Weather, or Questions",
                placeholder="e.g., Going to dinner in cool evening weather—what jacket and shoes work best?",
                lines=3,
            )
            submit_btn = gr.Button("Get Styling Advice", variant="primary")

        with gr.Column(scale=1):
            output_box = gr.Markdown(
                label="Stylist Recommendations",
                value="*Your personalized outfit breakdown and styling suggestions will appear here.*",
            )

    submit_btn.click(
        fn=style_consultation,
        inputs=[image_input, occasion_input, budget_input, notes_input],
        outputs=output_box,
    )


if __name__ == "__main__":
    demo.launch(
        theme=gr.themes.Soft(),
        server_name="0.0.0.0",
        server_port=int(os.environ.get("PORT", 7860)),
    )
    
