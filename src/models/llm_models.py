from langchain.chat_models import init_chat_model
from src.utils import config_setting

llm = init_chat_model("google_genai:gemini-3.5-flash-lite", temperature=0)