"""Settings (from .env) and YAML config loading."""
from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")


def _path(value: str) -> Path:
    p = Path(value)
    return p if p.is_absolute() else ROOT / p


def _bool(value: str | None, default: bool = False) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    ollama_host: str
    llm_model: str
    vlm_model: str
    embed_model: str
    db_path: Path
    cache_dir: Path
    chroma_dir: Path
    precomputed_dir: Path
    demo_mode: bool
    use_llm: str  # "auto" | "true" | "false"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    db_path = _path(os.getenv("DB_PATH", "data/index.db"))
    return Settings(
        ollama_host=os.getenv("OLLAMA_HOST", "http://localhost:11434"),
        llm_model=os.getenv("LLM_MODEL", "qwen2.5:7b"),
        vlm_model=os.getenv("VLM_MODEL", "qwen2.5vl:7b"),
        embed_model=os.getenv("EMBED_MODEL", "nomic-embed-text"),
        db_path=db_path,
        cache_dir=_path(os.getenv("CACHE_DIR", "data/cache")),
        chroma_dir=_path(os.getenv("CHROMA_DIR", "data/chroma")),
        precomputed_dir=_path(os.getenv("PRECOMPUTED_DIR", "data/precomputed")),
        demo_mode=_bool(os.getenv("DEMO_MODE")),
        use_llm=os.getenv("USE_LLM", "auto").strip().lower(),
    )


def load_yaml(name: str) -> object:
    with open(ROOT / "config" / name, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


@lru_cache(maxsize=1)
def zones_config() -> dict:
    return load_yaml("zones.yaml")


@lru_cache(maxsize=1)
def rules_config() -> list:
    return load_yaml("rules.yaml")
