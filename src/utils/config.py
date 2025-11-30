from pydantic_settings import BaseSettings, SettingsConfigDict
from dotenv import load_dotenv

_ = load_dotenv()

class Settings(BaseSettings):
    openai_api_key: str
    user_agent: str
    tavily_api_key: str
    weather_api_key: str
    air_quality_api_key: str

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="allow")

config_setting = Settings()