from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    model_config = {"env_file": ".env", "env_file_encoding": "utf-8"}

    openai_api_key: str = ""
    anthropic_api_key: str = ""

    # Per-category thresholds (0.0 ~ 1.0)
    threshold_violence: float = 0.7
    threshold_sexual: float = 0.7
    threshold_self_harm: float = 0.5
    threshold_child_exploitation: float = 0.3  # lower = stricter (zero-tolerance)

    enable_claude_backend: bool = True
    max_image_size_mb: int = 10


settings = Settings()
