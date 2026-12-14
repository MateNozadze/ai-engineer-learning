
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    gemini_api_key: str=""
    llm_model: str="gemini-3.8-flash"
    embedding_model: str="all-MiniLM-L6-v2"
    chunk_size: int=500
    chunk_overlap: int=100
    top_k: int=3
    min_score: float=0.3
    data_dir: str="data"
    max_upload_mb: int=10
    model_config = SettingsConfigDict(env_file=".env")

settings = Settings()