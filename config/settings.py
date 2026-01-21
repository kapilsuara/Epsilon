"""
Configuration settings using Pydantic for validation.
Follows Single Responsibility Principle - only handles configuration.
"""
import os
from functools import lru_cache
from typing import Optional

from pydantic import BaseModel, Field
from dotenv import load_dotenv


class PostgresSettings(BaseModel):
    """PostgreSQL database configuration."""
    user: str = Field(default="apple")
    password: str = Field(default="2003")
    host: str = Field(default="localhost")
    port: int = Field(default=5432)
    database: str = Field(default="zenalystai")

    @property
    def connection_url(self) -> str:
        """Generate SQLAlchemy connection URL."""
        return f"postgresql://{self.user}:{self.password}@{self.host}:{self.port}/{self.database}"

    @property
    def dsn(self) -> str:
        """Generate psycopg2 DSN string."""
        return f"host={self.host} port={self.port} dbname={self.database} user={self.user} password={self.password}"


class AnthropicSettings(BaseModel):
    """Anthropic API configuration."""
    api_key: str = Field(default="")
    model: str = Field(default="claude-sonnet-4-20250514")
    max_tokens: int = Field(default=4096)
    temperature: float = Field(default=0.1)


class Settings(BaseModel):
    """Main application settings - aggregates all configurations."""
    postgres: PostgresSettings = Field(default_factory=PostgresSettings)
    anthropic: AnthropicSettings = Field(default_factory=AnthropicSettings)
    log_level: str = Field(default="INFO")

    class Config:
        env_file = ".env"


@lru_cache()
def get_settings() -> Settings:
    """
    Get cached settings instance.
    Loads environment variables and creates Settings object.
    """
    # Load .env file from project root
    env_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), ".env")
    load_dotenv(env_path)

    postgres = PostgresSettings(
        user=os.getenv("POSTGRES_USER", "apple"),
        password=os.getenv("POSTGRES_PASSWORD", "2003"),
        host=os.getenv("POSTGRES_HOST", "localhost"),
        port=int(os.getenv("POSTGRES_PORT", "5432")),
        database=os.getenv("POSTGRES_DB", "zenalystai"),
    )

    anthropic = AnthropicSettings(
        api_key=os.getenv("ANTHROPIC_API_KEY", ""),
        model=os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-20250514"),
        max_tokens=int(os.getenv("ANTHROPIC_MAX_TOKENS", "4096")),
        temperature=float(os.getenv("ANTHROPIC_TEMPERATURE", "0.1")),
    )

    return Settings(
        postgres=postgres,
        anthropic=anthropic,
        log_level=os.getenv("LOG_LEVEL", "INFO"),
    )
