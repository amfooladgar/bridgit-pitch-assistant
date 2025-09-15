from pydantic_settings import BaseSettings, SettingsConfigDict
from typing import Optional


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # Backends
    VECTOR_BACKEND: str = "chroma"  # or "pinecone"

    # Chroma
    CHROMA_PERSIST_DIR: str = ".chroma"

    # Pinecone
    PINECONE_API_KEY: Optional[str] = None
    PINECONE_INDEX_NAME: str = "bridgit-rag"
    PINECONE_CLOUD: str = "aws"
    PINECONE_REGION: str = "us-west-2"

    # OpenAI
    OPENAI_API_KEY: str
    EMBEDDING_MODEL: str = "text-embedding-3-small"
    GENERATION_MODEL: str = "gpt-4o-mini"

    # Retrieval
    K_PUBLIC: int = 5
    K_PRIVATE: int = 5
    TOP_K: int = 5


settings = Settings()  # validated at import time
