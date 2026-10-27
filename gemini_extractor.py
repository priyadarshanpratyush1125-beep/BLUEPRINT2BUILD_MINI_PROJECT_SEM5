import concurrent.futures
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

EXTRACTION_PROMPT = """You are an expert civil engineering quantity surveyor analyzing a residential 2D floor plan blueprint for an unfinished grey-structure cost estimation.
Return ONLY a valid JSON object without markdown fences, commentary, or extra text:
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
  "num_columns": int,
  "foundation_depth_m": float,
  "plinth_height_m": float,
  "steel_intensity_kg_per_m3": float,
  "total_door_area_m2": float,
  "total_window_area_m2": float,
  "notes": "key observations about dimensions, structural column grid, and assumptions"
}

Rules:
1. If dimensions (e.g. room size, total area, wall length) are legible on the plan, read them accurately and convert to metres.
2. If total floor area is not explicitly written, compute the sum of room areas + circulation walls.
3. For standard residential houses in Mumbai, if structural parameters are not written, use realistic defaults:
   - wall_height_m: ~3.0m
   - wall_thickness_mm: 200mm external, 100mm internal
   - slab_area_m2: ~1.08 × floor area (includes roof eaves overhang)
   - slab_thickness_mm: ~135mm (standard 5-inch to 5.5-inch slab)
   - num_columns: approximately 1 column every 7 to 8 m² of floor area (e.g., 12 to 16 columns for 100 m²)
   - foundation_depth_m: ~1.5m (standard isolated footing depth in Mumbai)
   - plinth_height_m: ~0.6m (plinth beam level above natural ground)
   - steel_intensity_kg_per_m3: ~105.0 kg/m³ of structural RCC
4. In "notes", clearly list what was directly read vs estimated. Do NOT invent unrealistic values.
"""

def get_default_features() -> Dict[str, Any]:
    """
    Returns realistic benchmark features for a standard 100 m² (1,076.4 sq ft / 119.6 sq gaj)
    3BHK residential ground-floor house in Mumbai.
    """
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
        "slab_thickness_mm": 135.0,
        "num_columns": 14,
        "foundation_depth_m": 1.5,
        "plinth_height_m": 0.6,
        "steel_intensity_kg_per_m3": 105.0,
        "total_door_area_m2": 14.0,
        "total_window_area_m2": 9.6,
        "notes": "Benchmark 3BHK ground-floor house (100 m² / 1,076.4 sq ft). RCC frame with 14 isolated footings, 200mm external masonry, and 108 m² roof slab.",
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

def preprocess_and_compress_image(image_input: Any, max_dim: int = 1024) -> bytes:
    """
    Downscale high-resolution blueprint images to max_dim (default 1024px)
    and compress to lightweight JPEG (~60-90 KB). This prevents network upload
    hangs and drastically reduces Gemini API response time.
    """
    if isinstance(image_input, Image.Image):
        pil_img = image_input
    elif isinstance(image_input, (str, Path)):
        pil_img = Image.open(image_input)
    elif isinstance(image_input, bytes):
        pil_img = Image.open(io.BytesIO(image_input))
    elif hasattr(image_input, "getvalue"):
        pil_img = Image.open(io.BytesIO(image_input.getvalue()))
    elif hasattr(image_input, "read"):
        data = image_input.read()
        pil_img = Image.open(io.BytesIO(data))
        if hasattr(image_input, "seek"):
            image_input.seek(0)
    else:
        raise ValueError(f"Unsupported image input type: {type(image_input)}")

    # Convert to RGB if needed
    if pil_img.mode != "RGB":
        pil_img = pil_img.convert("RGB")

    # Resize if larger than max_dim
    w, h = pil_img.size
    if max(w, h) > max_dim:
        scale = max_dim / float(max(w, h))
        new_w, new_h = int(w * scale), int(h * scale)
        pil_img = pil_img.resize((new_w, new_h), Image.Resampling.LANCZOS)

    buf = io.BytesIO()
    pil_img.save(buf, format="JPEG", quality=85, optimize=True)
    return buf.getvalue()

def _call_gemini_single_model(client, model_name: str, img_bytes: bytes) -> str:
    """Execute a single generate_content call with fast non-thinking configuration."""
    from google.genai import types
    img_part = types.Part.from_bytes(data=img_bytes, mime_type="image/jpeg")
    
    # Disable thinking tokens (budget=0) to guarantee 2-4 second response time
    config = types.GenerateContentConfig(
        thinking_config=types.ThinkingConfig(thinking_budget=0),
        temperature=0.1,
    )
    response = client.models.generate_content(
        model=model_name,
        contents=[img_part, EXTRACTION_PROMPT],
        config=config,
    )
    if response and response.text:
        return response.text
    raise ValueError(f"Empty response from model {model_name}")

def extract_features(
    image: Union[str, Path, bytes, io.BytesIO, Image.Image, Any],
    api_key: Optional[str] = None,
    preferred_model: Optional[str] = None,
    timeout_seconds: float = 12.0,
) -> Dict[str, Any]:
    """
    Extract structural and dimensional features from a 2D blueprint image using Gemini Vision API.
    Uses fast image pre-compression, thinking_budget=0, and strict timeouts to prevent freezing.
    """
    resolved_key = (api_key or os.getenv("GEMINI_API_KEY", "")).strip()
    if not resolved_key:
        raise RuntimeError(
            "GEMINI_API_KEY is not configured.\n\n"
            "Please create or update your .env file with:\n"
            "GEMINI_API_KEY=your_gemini_api_key_here\n\n"
            "Alternatively, enter the API key directly in the Streamlit sidebar, "
            "or click 'Load Benchmark 100 m² 3BHK Features'."
        )

    # Fast image optimization (100x payload reduction, < 80 KB)
    img_bytes = preprocess_and_compress_image(image, max_dim=800)

    from google import genai
    from google.genai import types

    # Set client-level timeout in milliseconds (minimum 10,000 ms per SDK requirement)
    client_timeout_ms = int(max(timeout_seconds, 10.0) * 1000)
    client = genai.Client(
        api_key=resolved_key,
        http_options=types.HttpOptions(timeout=client_timeout_ms),
    )

    # Determine priority candidate models (gemini-3.5-flash is current active standard)
    if preferred_model and preferred_model.strip() and "Auto" not in preferred_model:
        candidate_models = [preferred_model.strip()]
    else:
        candidate_models = ["gemini-3.5-flash", "gemini-3.5-flash-lite", "gemini-3.1-flash-lite"]

    raw_text: Optional[str] = None
    last_error: Optional[Exception] = None

    for model_name in candidate_models:
        logging.info(f"Connecting to Gemini Vision model: {model_name}...")
        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
                future = executor.submit(_call_gemini_single_model, client, model_name, img_bytes)
                raw_text = future.result(timeout=timeout_seconds)

            if raw_text:
                logging.info(f"Gemini Vision successfully extracted floor plan via {model_name}")
                break
        except concurrent.futures.TimeoutError:
            last_error = TimeoutError(f"Gemini API timed out after {timeout_seconds} seconds on {model_name}.")
            logging.warning(str(last_error))
        except Exception as e:
            last_error = e
            logging.warning(f"Model '{model_name}' encountered: {e}. Trying next candidate...")

    if not raw_text:
        raise RuntimeError(
            f"Gemini Vision API request did not complete.\n"
            f"Details: {last_error}\n\n"
            "Troubleshooting:\n"
            "1. Verify your GEMINI_API_KEY at https://aistudio.google.com/.\n"
            "2. If network latency is high or key quota is exceeded, use the "
            "'Load Benchmark 100 m² 3BHK Features' button to continue without delay."
        )

    try:
        cleaned = clean_json_text(raw_text)
        data = json.loads(cleaned)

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
        print(f"  {k:27s}: {v}")
