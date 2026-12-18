from __future__ import annotations

from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables and .env."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    promptlab_container: bool = False
    promptlab_host: str = "127.0.0.1"
    promptlab_port: int = 8000
    promptlab_data_dir: Path = Path("./data")

    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "t-tech/T-lite-it-2.1:q4_K_M"
    promptlab_mock_ollama: bool = False

    neo4j_uri: str = "bolt://localhost:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: str = ""
    neo4j_database: str = "neo4j"
    promptlab_sync_neo4j: bool = False

    @property
    def datasets_dir(self) -> Path:
        return self.promptlab_data_dir / "datasets"

    @property
    def experiments_dir(self) -> Path:
        return self.promptlab_data_dir / "experiments"

    @property
    def dataset_index_path(self) -> Path:
        return self.datasets_dir / "index.json"


settings = Settings()
