# 👔 AI Personal Stylist

A multimodal AI wardrobe consultant and personal styling web application powered by **Google Gemini (`gemini-3.5-flash-lite`)**, **Python**, and **Gradio**. Users can upload an outfit or single garment photo—or describe items in their closet—to receive tailored feedback on fit, color harmony, proportions, and occasion-appropriate styling.

🔗 **Live Demo:** [https://ai-personal-stylist-8zy1.onrender.com](https://ai-personal-stylist-8zy1.onrender.com)  
*(Note: Hosted on Render's free tier; initial cold-start requests may take ~50 seconds to wake the container.)*

---

## ✨ Key Features

* **Multimodal Outfit Analysis:** Evaluates uploaded clothing photos alongside text context (occasion, weather, wardrobe/budget goals) using `gemini-3.5-flash-lite`.
* **Actionable Styling Breakdowns:** Delivers structured feedback covering color contrast, layering, footwear pairings, accessories, and tailoring adjustments.
* **Memory-Safe Vision Pipeline:** Engineered to run reliably within a **512MB RAM** cloud container without Out-of-Memory (OOM) crashes when processing high-resolution mobile camera photos.

---

## 🏗️ Architecture & Engineering Highlights

```text
[Mobile / Desktop Browser]
        │  (Image Upload + Occasion / Budget / Notes)
        ▼
[Gradio Web UI (queue=False, ssr_mode=False)]
        │  (Filepath-based handoff — avoids loading raw arrays in RAM)
        ▼
[Pillow Image Pipeline]
        │  (EXIF auto-orientation → 640×640 thumbnail → JPEG bytes → temp file cleanup + gc.collect())
        ▼
[Google GenAI SDK (`google-genai`)]
        │  (25s HTTP timeout, system instructions, temperature=0.7)
        ▼
[Gemini 3.5 Flash-Lite API] ──▶ Structured Markdown Styling Advice
