"""Settings read from environment variables."""

import math
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

DEFAULT_MODEL = "claude-sonnet-5-5"
DEFAULT_TIMEOUT = 300.0
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8000
EFFORT_LEVELS = ("low", "medium", "high", "xhigh", "max")

# POLICIES.md lives at the root of the repository, which uv installs in editable mode.
REPO_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Settings:
    model: str = DEFAULT_MODEL
    # None leaves the effort to the API default of the model.
    effort: str | None = None
    timeout: float = DEFAULT_TIMEOUT
    host: str = DEFAULT_HOST
    port: int = DEFAULT_PORT
    db_path: Path = Path("var/techstore.db")
    policies_path: Path = REPO_ROOT / "POLICIES.md"
    cors_origins: tuple[str, ...] = ()

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> "Settings":
        env = os.environ if env is None else env

        def text(name: str, default: str) -> str:
            return env.get(name, "").strip() or default

        origins = tuple(o.strip() for o in text("AGENT_CORS_ORIGINS", "").split(",") if o.strip())
        if "*" in origins:
            raise ValueError("AGENT_CORS_ORIGINS must list explicit origins, '*' is not allowed.")
        return cls(
            model=text("ANTHROPIC_MODEL", DEFAULT_MODEL),
            effort=parse_effort(text("ANTHROPIC_EFFORT", "")),
            timeout=_timeout(text("ANTHROPIC_TIMEOUT", str(DEFAULT_TIMEOUT))),
            host=text("AGENT_HOST", DEFAULT_HOST),
            port=_port(text("AGENT_PORT", str(DEFAULT_PORT))),
            db_path=Path(text("AGENT_DB_PATH", str(cls.db_path))),
            policies_path=Path(text("AGENT_POLICIES_PATH", str(cls.policies_path))),
            cors_origins=origins,
        )


def parse_effort(raw: str, name: str = "ANTHROPIC_EFFORT") -> str | None:
    """The effort level, or None for an empty value. `name` is the variable it came from."""
    if not raw:
        return None
    if raw not in EFFORT_LEVELS:
        levels = ", ".join(EFFORT_LEVELS)
        raise ValueError(f"{name} must be one of {levels}, got {raw!r}.")
    return raw


def _timeout(raw: str) -> float:
    message = f"ANTHROPIC_TIMEOUT must be a positive number of seconds, got {raw!r}."
    try:
        value = float(raw)
    except ValueError:
        raise ValueError(message) from None
    if not math.isfinite(value) or value <= 0:
        raise ValueError(message)
    return value


def _port(raw: str) -> int:
    message = f"AGENT_PORT must be a port number from 1 to 65535, got {raw!r}."
    try:
        value = int(raw)
    except ValueError:
        raise ValueError(message) from None
    if not 1 <= value <= 65535:
        raise ValueError(message)
    return value
