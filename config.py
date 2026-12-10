import os
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    APP_HOST: str = "127.0.0.1"
    APP_PORT: int = 8000

    MONGODB_URI: str = "mongodb://127.0.0.1:27017"
    MONGODB_DB_NAME: str = "face_recognition_db"
    MONGODB_SERVER_SELECTION_TIMEOUT_MS: int = 3000

    INSIGHTFACE_MODEL_NAME: str = "buffalo_l"
    INSIGHTFACE_ROOT: str = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "models")
    )
    DETECTION_SIZE: int = 640

    SIMILARITY_THRESHOLD: float = 0.50
    DUPLICATE_SIMILARITY_THRESHOLD: float = 0.92
    HISTORY_RETENTION_DAYS: int = 90
    MAX_UPLOAD_SIZE_MB: int = 10
    ALLOWED_EXTENSIONS: tuple[str, ...] = (".jpg", ".jpeg", ".png", ".webp")
    ALLOWED_MIME_TYPES: tuple[str, ...] = ("image/jpeg", "image/png", "image/webp")


settings = Settings()
