from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Every setting comes from an environment variable of the same name (see docker-compose.yml)."""

    model_config = SettingsConfigDict(extra="ignore")

    # --- LLM: vLLM's OpenAI-compatible server ---
    llm_base_url: str = "http://llm:9000"
    llm_model: str = "qwen-coder"
    llm_api_key: str = "EMPTY"
    # Qwen's recommended sampling for precise coding in thinking mode.
    llm_temperature: float = 0.6
    llm_top_p: float = 0.95
    llm_top_k: int = 20
    # Reasoning tokens count against this limit, so keep it generous.
    llm_max_tokens: int = 16384
    llm_timeout: float = 600.0
    llm_enable_thinking: bool = True

    # --- Chroma ---
    chroma_host: str = "chroma"
    chroma_port: int = 8000
    chroma_collection: str = "books"

    # --- Embeddings run on CPU so the GPU stays 100% dedicated to the LLM ---
    embed_model: str = "BAAI/bge-small-en-v1.5"
    fastembed_cache: str = "/models/fastembed"

    # --- Ingestion ---
    books_dir: str = "/books"
    upload_dir: str = "/data/uploads"
    auto_ingest: bool = True
    chunk_size: int = Field(1200, ge=200)
    chunk_overlap: int = Field(200, ge=0)
    max_upload_mb: int = 300

    # --- Agent ---
    checkpoint_db: str = "/data/checkpoints.sqlite"
    retrieval_top_k: int = Field(6, ge=1, le=12)
    retrieval_min_score: float = 0.0  # cosine similarity floor, 0 disables filtering
    max_tool_rounds: int = Field(4, ge=1, le=10)
    max_history_messages: int = Field(40, ge=4)
    api_key: str = ""  # if set, every endpoint except /health requires the X-API-Key header


@lru_cache
def get_settings() -> Settings:
    return Settings()
