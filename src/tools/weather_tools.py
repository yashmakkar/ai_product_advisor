from langchain.tools import tool
from urllib.parse import quote

import requests
from requests.exceptions import RequestException, Timeout
from src.utils import config_setting


def _request_error(e: RequestException) -> dict:
    # never return str(e): it contains the request URL, including the API key
    status = e.response.status_code if e.response is not None else type(e).__name__
    return {"error": f"Request failed: {status}"}


@tool
def current_weather(location: str) -> dict | None:
    """Fetch current weather for a given location using OpenWeather."""
    url = "https://api.openweathermap.org/data/2.5/weather"
    params = {
        "q": location,
        "units": "metric",
        "appid": config_setting.weather_api_key,
    }
    headers = {"accept": "application/json"}

    try:
        response = requests.get(url, headers=headers, params=params, timeout=10)
        response.raise_for_status()  # Raises for HTTP 4xx/5xx

        return response.json()

    except RequestException as e:
        return _request_error(e)
    

@tool
def current_aqi(location: str) -> dict:
    """Fetch current AQI for a given location using WAQI API."""
    url = f"https://api.waqi.info/feed/{quote(location, safe='')}/"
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
        return _request_error(e)
    

if __name__ == "__main__":
    print(current_aqi.invoke("bengaluru"))