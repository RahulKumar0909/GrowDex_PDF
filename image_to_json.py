# app/image_to_json.py

import os
import base64
import json
from typing import List, Dict, Any
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage
from PIL import Image

load_dotenv()

# ------------------ Helper: Convert image to base64 ------------------
def encode_image_to_base64(img: Image) -> str:
    """Encode a PIL Image object to base64 (PNG format)."""
    import io
    buffer = io.BytesIO()
    img.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


# ------------------ Core Function ------------------
def extract_text_from_images(images: List[Image]) -> List[Dict[str, Any]]:
    """
    Uses Gemini (via LangChain) to extract structured data from each image page.
    Returns a list of dictionaries: [{"page": 1, "data": {...}}, ...]
    """

    model = ChatGoogleGenerativeAI(
        model="gemini-1.5-pro",
        temperature=0,
        google_api_key=os.getenv("GOOGLE_API_KEY")
    )

    results = []

    for i, img in enumerate(images, start=1):
        img_base64 = encode_image_to_base64(img)

        prompt = f"""
        You are analyzing page {i} of a pitch deck.
        Extract all key data points (numbers, names, charts, insights)
        and return them in clean, structured JSON format.
        """

        # Send image + text to Gemini
        response = model.invoke([
            HumanMessage(
                content=[
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": f"data:image/png;base64,{img_base64}"}
                ]
            )
        ])

        raw_content = response.content

        # Try parsing into JSON (handle cases with backticks or invalid formatting)
        parsed_data = None
        if isinstance(raw_content, str):
            try:
                # Remove code block markers if present
                if raw_content.startswith("```json"):
                    raw_content = raw_content[7:]
                if raw_content.endswith("```"):
                    raw_content = raw_content[:-3]
                # Strip whitespace
                cleaned = raw_content.strip()
                parsed_data = json.loads(cleaned)
            except json.JSONDecodeError:
                parsed_data = {"raw_text": raw_content}
        else:
            parsed_data = {"raw_text": str(raw_content)}

        results.append({
            "page": i,
            "data": parsed_data
        })

    print(json.dumps(results, indent=2))
    return results


# # ------------------ Main Runner ------------------
# if __name__ == "__main__":
#     image_folder = r"pitch_deck_gowdex\01_pdf2img_images"

#     # Get all PNG files, sorted by name (page_1.png, page_2.png, etc.)
#     image_files = sorted(
#         [os.path.join(image_folder, f) for f in os.listdir(image_folder) if f.endswith(".png")]
#     )

#     # Load each image into a list
#     images = [Image.open(f) for f in image_files]

#     # Run extraction
#     extract_text_from_images(images)
