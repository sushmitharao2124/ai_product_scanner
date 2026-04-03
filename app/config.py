from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")

    # WhatsApp Meta Cloud API
    whatsapp_phone_number_id: str
    whatsapp_access_token: str
    whatsapp_verify_token: str

    # Ollama
    ollama_base_url: str = "http://localhost:11434"
    ollama_vision_model: str = "qwen3-vl:8b"
    ollama_text_model: str = "qwen3:latest"

    # App
    app_host: str = "0.0.0.0"
    app_port: int = 8000
    log_level: str = "INFO"

    # Open Food Facts
    off_user_agent: str = "AIProductScanner/1.0"


settings = Settings()
