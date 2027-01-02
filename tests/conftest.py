import os

# Dummy keys so modules import; tests never call a real API.
for name in ("GEMINI_API_KEY", "TAVILY_API_KEY", "WEATHER_API_KEY", "AIR_QUALITY_API_KEY"):
    os.environ[name] = "test-key"
os.environ["LANGSMITH_TRACING"] = "false"
