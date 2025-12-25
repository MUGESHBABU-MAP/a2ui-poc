# Copyright 2025 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import json
import logging
import os
from typing import Any

from google import genai
from google.adk.tools.tool_context import ToolContext
from google.genai import types

logger = logging.getLogger(__name__)

# Import restaurant data from data.py
try:
    from data import RESTAURANTS
    RESTAURANT_DATA = RESTAURANTS
except ImportError as e:
    logger.warning(f"Could not import restaurant data from data.py: {e}")
    RESTAURANT_DATA = []


def _replace_base_url_in_obj(obj: Any, base_url: str) -> Any:
    if isinstance(obj, str):
        return obj.replace("http://localhost:10002", base_url)
    if isinstance(obj, list):
        return [_replace_base_url_in_obj(v, base_url) for v in obj]
    if isinstance(obj, dict):
        return {k: _replace_base_url_in_obj(v, base_url) for k, v in obj.items()}
    return obj


def _convert_numeric_rating_to_stars(rating: float) -> str:
    """Convert a numeric rating (1.0-5.0) to star representation."""
    if not isinstance(rating, (int, float)) or rating < 1.0 or rating > 5.0:
        return "★★★★☆"  # Default to 4 stars

    full_stars = int(rating)
    has_half_star = (rating - full_stars) >= 0.5

    stars = "★" * full_stars
    if has_half_star:
        stars += "☆"
    stars += "☆" * (5 - len(stars))

    return stars


def get_restaurants(cuisine: str, location: str, tool_context: ToolContext, count: int = 5) -> str:
    """Use Gemini AI to search through restaurant data and find matches based on cuisine and location.
    Returns a JSON array of the most relevant restaurants.
    """
    logger.info(f"--- TOOL CALLED: get_restaurants (count: {count}) ---")
    logger.info(f"  - Cuisine: {cuisine}")
    logger.info(f"  - Location: {location}")

    if not RESTAURANT_DATA:
        logger.error("No restaurant data available")
        return json.dumps([])

    # Check if API key is available
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key or api_key == "your_valid_api_key_here":
        logger.error("GEMINI_API_KEY not properly set")
        return json.dumps([])

    # Use Gemini to intelligently search the restaurant data
    model = os.getenv("GEMINI_MODEL", "gemini-1.5-flash")

    # Convert restaurant data to JSON string for Gemini
    restaurant_data_json = json.dumps(RESTAURANT_DATA, indent=2)

    prompt = f"""
You are a restaurant recommendation expert. I have a database of restaurants, and I need you to find the best matches for a user's request.

RESTAURANT DATABASE:
{restaurant_data_json}

USER REQUEST:
Find {count} restaurants for cuisine: "{cuisine}" in location: "{location}"

INSTRUCTIONS:
1. Search through the restaurant database above
2. Find restaurants that match the cuisine type (e.g., "Chinese" matches "Chinese", "Italian" matches "Italian")
3. Find restaurants in the requested location (e.g., "New York" matches "New York", "San Francisco" matches "San Francisco")
4. Return a JSON array of the top {count} most relevant restaurants
5. Each restaurant object should include: name, detail, imageUrl, rating, infoLink, address
6. Do NOT include the cuisine or location fields in the output
7. If no perfect matches exist, return the closest alternatives
8. Return only valid JSON array, no additional text or explanation

Return your response as a JSON array only.
"""

    try:
        client = genai.Client()
        response = client.models.generate_content(
            model=model,
            contents=types.Part.from_text(text=prompt),
            config=types.GenerateContentConfig(temperature=0.1, top_p=0.95, top_k=40),
        )

        text_out = response.text.strip()

        # Clean up the response - remove markdown formatting if present
        if text_out.startswith("```json"):
            text_out = text_out[7:]
        if text_out.startswith("```"):
            text_out = text_out[3:]
        if text_out.endswith("```"):
            text_out = text_out[:-3]
        text_out = text_out.strip()

        logger.info(f"Gemini response: {text_out[:500]}...")

        # Parse the JSON response
        parsed_restaurants = json.loads(text_out)

        if not isinstance(parsed_restaurants, list):
            logger.error("Gemini response is not a list")
            return json.dumps([])

        # Ensure ratings are in star format
        for restaurant in parsed_restaurants:
            if "rating" in restaurant and isinstance(restaurant["rating"], str) and not restaurant["rating"].startswith("★"):
                # If rating is numeric string, convert to stars
                try:
                    rating_num = float(restaurant["rating"])
                    restaurant["rating"] = _convert_numeric_rating_to_stars(rating_num)
                except (ValueError, TypeError):
                    pass  # Keep as-is if not numeric

        # Replace local base urls if the tool context provides one
        if base_url := tool_context.state.get("base_url"):
            parsed_restaurants = _replace_base_url_in_obj(parsed_restaurants, base_url)
            logger.info(f'Updated base URL from tool context: {base_url}')

        # Slice to requested count (in case Gemini returned more)
        items = parsed_restaurants[:count]
        logger.info(f"  - Gemini found {len(items)} restaurants.")
        return json.dumps(items)

    except Exception as e:
        logger.exception(f"Error calling Gemini for restaurant search: {e}")
        # Fallback: return simple filtered results
        logger.info("Falling back to basic filtering")

        cuisine_lower = cuisine.lower() if cuisine else ""
        location_lower = location.lower() if location else ""

        filtered = []
        for restaurant in RESTAURANT_DATA:
            if (cuisine_lower in restaurant.get("cuisine", "").lower() and
                location_lower in restaurant.get("location", "").lower()):
                restaurant_copy = {k: v for k, v in restaurant.items() if k not in ["cuisine", "location"]}
                filtered.append(restaurant_copy)

        items = filtered[:count]
        logger.info(f"  - Fallback found {len(items)} restaurants.")
        return json.dumps(items)
