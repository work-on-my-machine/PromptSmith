from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env")


@dataclass(frozen=True)
class Settings:
    generation_provider: str
    llm_api_key: str
    llm_base_url: str
    llm_model: str
    embedding_model: str
    chroma_path: Path
    top_k: int


def get_settings() -> Settings:
    raw_top_k = os.getenv("TOP_K", "5")
    try:
        top_k = max(1, min(int(raw_top_k), 10))
    except ValueError:
        top_k = 5

    raw_chroma_path = Path(os.getenv("CHROMA_PATH", "./.chroma"))
    chroma_path = raw_chroma_path if raw_chroma_path.is_absolute() else PROJECT_ROOT / raw_chroma_path

    return Settings(
        generation_provider=os.getenv("GENERATION_PROVIDER", "openai").strip().lower(),
        llm_api_key=os.getenv("LLM_API_KEY", "").strip(),
        llm_base_url=os.getenv("LLM_BASE_URL", "https://api.openai.com/v1").rstrip("/"),
        llm_model=os.getenv("LLM_MODEL", "").strip(),
        embedding_model=os.getenv(
            "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
        ).strip(),
        chroma_path=chroma_path,
        top_k=top_k,
    )
