from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    groq_api_key: str                                
    groq_model: str 
    max_chars: int                          

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")


settings = Settings()

GROQ_API_KEY = settings.groq_api_key
GROQ_MODEL = settings.groq_model
MAX_CHARS = settings.max_chars
