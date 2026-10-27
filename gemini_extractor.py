import io
import json
import logging
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Union
from dotenv import load_dotenv
from PIL import Image

# Load environment variables from .env
load_dotenv()

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

EXTRACTION_PROMPT = """You are reading a residential floor plan image. Return ONLY a JSON object,
no markdown, no code fences:
{
"total_floor_area_m2": float,
"num_floors": int,
"num_bedrooms": int,
"num_bathrooms": int,
"num_kitchens": int,
"num_living_rooms": int,
"external_wall_length_m": float,
"internal_wall_length_m": float,
"wall_height_m": float,
"wall_thickness_mm": float,
"slab_area_m2": float,
"slab_thickness_mm": float,
"num_doors": int,
"num_windows": int,
"total_door_area_m2": float,
"total_window_area_m2": float,
"floor_tiles_area_m2": float,
"paint_area_m2": float,
"notes": "any important observations or estimates"
}
Rules:
If a dimension is written on the plan, read it. Convert to metres if needed.
If not readable, ESTIMATE from typical residential proportions and say so in "notes".
Do NOT invent values without rationale."""

def get_default_features() -> Dict[str, Any]:
    """Returns realistic default features for a 100 m2, 3 BHK Indian residential flat."""
    return {
        "total_floor_area_m2": 100.0,
        "num_floors": 1,
        "num_bedrooms": 3,
        "num_bathrooms": 2,
        "num_kitchens": 1,
        "num_living_rooms": 1,
        "external_wall_length_m": 42.0,
        "internal_wall_length_m": 35.0,
        "wall_height_m": 3.0,
        "wall_thickness_mm": 200.0,
        "slab_area_m2": 108.0,
        "slab_thickness_mm": 150.0,
        "num_doors": 7,
        "num_windows": 6,
        "total_door_area_m2": 14.0,
        "total_window_area_m2": 9.6,
        "floor_tiles_area_m2": 95.0,
        "paint_area_m2": 450.0,
        "notes": "Default realistic 100 m² 3BHK residential floor plan estimates.",
    }

def clean_json_text(text: str) -> str:
    """Strip markdown backticks or any commentary around the JSON payload."""
    text = text.strip()
    match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", text, re.IGNORECASE)
    if match:
        text = match.group(1).strip()
    elif text.startswith("```"):
        text = text.strip("`").strip()
    return text

def get_available_gemini_models(client) -> List[str]:
    """
    Query Gemini ModelService.ListModels to dynamically find models supporting generateContent.
    Falls back to modern known stable model names if list call fails.
    """
    discovered: List[str] = []
    try:
        pager = client.models.list()
        for m in pager:
            m_name = getattr(m, "name", "")
            # Strip 'models/' prefix if present
            clean_name = m_name[7:] if m_name.startswith("models/") else m_name
            actions = getattr(m, "supported_actions", []) or []
            if not actions or "generateContent" in actions:
                if "gemini" in clean_name.lower():
                    discovered.append(clean_name)
        if discovered:
            logging.info(f"Discovered {len(discovered)} available Gemini models from API.")
    except Exception as e:
        logging.warning(f"Could not dynamically list models ({e}). Using standard candidate list.")

    # High-priority candidate models (most stable / current first)
    fallback_priority = [
        "gemini-2.0-flash",
        "gemini-2.0-flash-001",
        "gemini-2.0-flash-lite",
        "gemini-2.5-flash",
        "gemini-1.5-flash-latest",
        "gemini-1.5-flash",
        "gemini-2.0-pro-exp-02-05",
        "gemini-1.5-pro",
        "gemini-1.5-pro-latest",
    ]

    ordered: List[str] = []
    # 1. Any discovered models matching our priority list in priority order
    for p in fallback_priority:
        if p in discovered and p not in ordered:
            ordered.append(p)
    # 2. Any other discovered models
    for d in discovered:
        if d not in ordered:
            ordered.append(d)
    # 3. Any fallback priority models not yet in the list
    for p in fallback_priority:
        if p not in ordered:
            ordered.append(p)

    return ordered

def extract_features(
    image: Union[str, Path, bytes, io.BytesIO, Image.Image, Any],
    api_key: Optional[str] = None,
    preferred_model: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Extract structural and dimensional features from a 2D blueprint image using Gemini Vision API.
    Raises RuntimeError with clear guidance if API key is missing or call fails.
    """
    resolved_key = (api_key or os.getenv("GEMINI_API_KEY", "")).strip()
    if not resolved_key:
        raise RuntimeError(
            "GEMINI_API_KEY is not configured.\n\n"
            "Please create or update your .env file with:\n"
            "GEMINI_API_KEY=your_gemini_api_key_here\n\n"
            "Alternatively, enter the API key directly in the Streamlit sidebar, "
            "or use the 'Load Default Realistic Features (Demo)' button."
        )

    # Convert input to PIL Image and JPEG/PNG bytes
    pil_img: Image.Image
    img_bytes: bytes
    if isinstance(image, Image.Image):
        pil_img = image
        buf = io.BytesIO()
        pil_img.save(buf, format="PNG")
        img_bytes = buf.getvalue()
    elif isinstance(image, (str, Path)):
        pil_img = Image.open(image)
        with open(image, "rb") as f:
            img_bytes = f.read()
    elif isinstance(image, bytes):
        img_bytes = image
        pil_img = Image.open(io.BytesIO(image))
    elif hasattr(image, "getvalue"):
        img_bytes = image.getvalue()
        pil_img = Image.open(io.BytesIO(img_bytes))
    elif hasattr(image, "read"):
        img_bytes = image.read()
        pil_img = Image.open(io.BytesIO(img_bytes))
        if hasattr(image, "seek"):
            image.seek(0)
    else:
        raise ValueError(f"Unsupported image input type: {type(image)}")

    from google import genai
    from google.genai import types

    client = genai.Client(api_key=resolved_key)

    # Determine list of models to try
    if preferred_model and preferred_model.strip() and preferred_model != "Auto-Detect":
        models_to_try = [preferred_model.strip()]
    else:
        models_to_try = get_available_gemini_models(client)

    last_error: Optional[Exception] = None
    attempted_models: List[str] = []
    raw_text: Optional[str] = None

    # Prepare image part
    img_part = types.Part.from_bytes(data=img_bytes, mime_type="image/png")

    for model_name in models_to_try:
        attempted_models.append(model_name)
        try:
            logging.info(f"Attempting blueprint extraction with Gemini model: {model_name}")
            response = client.models.generate_content(
                model=model_name,
                contents=[img_part, EXTRACTION_PROMPT],
            )
            if response and response.text:
                raw_text = response.text
                logging.info(f"Success with model: {model_name}")
                break
        except Exception as e:
            last_error = e
            logging.warning(f"Model '{model_name}' failed: {e}. Trying next candidate...")

    if raw_text is None:
        raise RuntimeError(
            f"Gemini API request failed across models {attempted_models}.\n"
            f"Last error: {last_error}\n\n"
            "Troubleshooting tips:\n"
            "1. Verify your GEMINI_API_KEY in Google AI Studio (https://aistudio.google.com/).\n"
            "2. Ensure your account has access to Gemini 2.0 Flash or 1.5 Pro.\n"
            "3. If your key has quota or regional restrictions, you can still test the app "
            "by clicking 'Load Default Realistic Features (Demo)'."
        )

    try:
        cleaned = clean_json_text(raw_text)
        data = json.loads(cleaned)

        # Merge with defaults to ensure all required fields are present
        defaults = get_default_features()
        for k, v in defaults.items():
            if k not in data or data[k] is None:
                data[k] = v
            elif k != "notes":
                if isinstance(v, int):
                    data[k] = int(round(float(data[k])))
                else:
                    data[k] = float(data[k])

        return data

    except json.JSONDecodeError as jde:
        raise RuntimeError(
            f"Failed to parse Gemini response as JSON.\n"
            f"Raw text received:\n{raw_text}\n\nError: {jde}"
        )

if __name__ == "__main__":
    print("[INFO] Testing get_default_features():")
    defaults = get_default_features()
    for k, v in defaults.items():
        print(f"  {k:25s}: {v}")
