from langchain.tools import tool
import requests
from requests.exceptions import RequestException, Timeout
from src.utils import config_setting


@tool
def current_weather(location: str) -> dict | None:
    """Fetch current weather for a given location using WeatherAPI."""
    url = "https://api.weatherapi.com/v1/current.json"
    params = {
        "q": location,
        "lang": "en",
        "key": config_setting.weather_api_key,
    }
    headers = {"accept": "application/json"}

    try:
        response = requests.get(url, headers=headers, params=params)
        response.raise_for_status()  # Raises for HTTP 4xx/5xx

        data = response.json()

        # WeatherAPI uses {"error": {...}} for API-level errors
        if "error" in data:
            return {"error": data["error"]["message"]}

        return data

    except RequestException as e:
        return {"error": f"Request failed: {str(e)}"}
    

@tool
def current_aqi(location: str) -> dict:
    """Fetch current AQI for a given location using WAQI API."""
    url = f"https://api.waqi.info/feed/{location}/"
    params = {
        "token": config_setting.air_quality_api_key,
    }

    try:
        response = requests.get(url, params=params, timeout=10)
        response.raise_for_status()

        data = response.json()

        # WAQI uses: { status: "ok" | "error", data: {...} }
        if data.get("status") == "error":
            return {"error": data.get("data", "Unknown error from API")}

        # Ensure 'data' and 'aqi' actually exist
        if "data" not in data or "aqi" not in data["data"]:
            return {"error": "AQI data not available for this location."}

        return data

    except Timeout:
        return {"error": "Request timed out while fetching AQI."}

    except RequestException as e:
        return {"error": f"Request failed: {str(e)}"}
    

if __name__ == "__main__":
    print(current_aqi.invoke("bengaluru"))