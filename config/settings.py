"""
Centralized configuration for the GenAI System.
All settings are managed here - single source of truth.
"""

from pydantic_settings import BaseSettings
from pathlib import Path
import os


class Settings(BaseSettings):
    """Application settings with environment variable support."""
    
    # ── Project Paths ──────────────────────────────────────────
    PROJECT_ROOT: Path = Path(__file__).parent.parent
    DATA_DIR: Path = PROJECT_ROOT / "data" / "documents"
    VECTOR_STORE_DIR: Path = PROJECT_ROOT / "data" / "vector_store"
    MODEL_CACHE_DIR: Path = PROJECT_ROOT / "data" / "model_cache"
    
    # ── Embedding Model ────────────────────────────────────────
    # This is a small, fast, and FREE model from HuggingFace
    EMBEDDING_MODEL_NAME: str = "sentence-transformers/all-MiniLM-L6-v2"
    EMBEDDING_DIMENSION: int = 384
    
    # ── LLM Configuration ─────────────────────────────────────
    # Using a small but capable model that can run on CPU/modest GPU
    LLM_MODEL_NAME: str = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
    MAX_NEW_TOKENS: int = 150
    TEMPERATURE: float = 0.7
    TOP_P: float = 0.9
    DEVICE: str = "auto"  # auto-detect GPU/CPU
    
    # ── Text Chunking ─────────────────────────────────────────
    CHUNK_SIZE: int = 300
    CHUNK_OVERLAP: int = 30
    
    # ── Vector Store ──────────────────────────────────────────
    COLLECTION_NAME: str = "document_intelligence"
    TOP_K_RESULTS: int = 2
    
    # ── API Configuration ─────────────────────────────────────
    API_HOST: str = "0.0.0.0"
    API_PORT: int = 8000
    API_TITLE: str = "Document Intelligence API"
    API_VERSION: str = "1.0.0"
    
    # ── Supported File Types ──────────────────────────────────
    SUPPORTED_EXTENSIONS: list = [".pdf", ".txt", ".docx"]
    
    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
    
    def ensure_directories(self):
        """Create all necessary directories if they don't exist."""
        self.DATA_DIR.mkdir(parents=True, exist_ok=True)
        self.VECTOR_STORE_DIR.mkdir(parents=True, exist_ok=True)
        self.MODEL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        print("All directories verified/created.")


# Singleton instance
settings = Settings()