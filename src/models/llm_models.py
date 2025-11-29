from langchain.chat_models import init_chat_model
from src.utils import config_setting

llm = init_chat_model("openai:gpt-4o-mini", temperature=0)