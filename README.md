# AI Personal Stylist

A multimodal AI personal styling web application built with **Google Gemini (`gemini-3.5-flash-lite`)**, **Python**, and **Gradio**. It analyzes reference outfit photos to extract structured clothing attributes, synthesizes a personalized **Style DNA** profile, and generates budget- and occasion-constrained outfit recommendations with direct Google Shopping links.

## Architecture & Key Patterns

1. **Multimodal Ingestion & Structured Extraction:** Processes multiple user-uploaded wardrobe photos and enforces strict JSON output schemas (`TypedDict`) to extract garments, color palettes, fit styles, and overall aesthetics.
2. **Context Synthesis (Memory Compression):** Aggregates individual outfit JSON records into a unified, editable 4-bullet **Style DNA** persona summary.
3. **Agentic Chaining & Retail Search Rendering:** Feeds the synthesized Style DNA alongside dynamic occasion, budget, and material constraints into a second generative pass, rendering interactive HTML outfit cards with URL-encoded Google Shopping search queries.

## Project Structure

```text
ai_personal_stylist/
├── app.py              # Full Gradio web app (vision analysis + outfit generation)
├── requirements.txt    # Python dependencies
└── README.md           # Project documentation
