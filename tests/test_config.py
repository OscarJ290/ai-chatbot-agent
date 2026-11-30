"""Settings from the environment."""

from pathlib import Path

import pytest

from techstore_agent.config import REPO_ROOT, Settings


def test_defaults():
    settings = Settings.from_env({})

    assert settings.model == "claude-sonnet-5-5"
    assert settings.effort is None
    assert settings.timeout == 300.0
    assert settings.host == "127.0.0.1"
    assert settings.port == 8000
    assert settings.cors_origins == ()
    assert settings.db_path == Path("var/techstore.db")
    assert settings.policies_path == REPO_ROOT / "POLICIES.md"
    assert settings.policies_path.is_file()


def test_values_from_the_environment():
    settings = Settings.from_env(
        {
            "ANTHROPIC_MODEL": "model-from-env",
            "ANTHROPIC_EFFORT": "low",
            "ANTHROPIC_TIMEOUT": "12.5",
            "AGENT_HOST": "0.0.0.0",
            "AGENT_PORT": "9000",
            "AGENT_DB_PATH": "other.db",
            "AGENT_CORS_ORIGINS": "http://localhost:3000, https://shop.example.com",
        }
    )

    assert settings.model == "model-from-env"
    assert settings.effort == "low"
    assert settings.timeout == 12.5
    assert settings.host == "0.0.0.0"
    assert settings.port == 9000
    assert settings.db_path == Path("other.db")
    assert settings.cors_origins == ("http://localhost:3000", "https://shop.example.com")


@pytest.mark.parametrize("value", ["0", "-1", "abc", "nan", "inf", "10s"])
def test_timeout_must_be_a_positive_number(value):
    with pytest.raises(ValueError, match="ANTHROPIC_TIMEOUT"):
        Settings.from_env({"ANTHROPIC_TIMEOUT": value})


@pytest.mark.parametrize("value", ["0", "70000", "http"])
def test_port_must_be_valid(value):
    with pytest.raises(ValueError, match="AGENT_PORT"):
        Settings.from_env({"AGENT_PORT": value})


@pytest.mark.parametrize("value", ["High", "none", "1"])
def test_effort_must_be_a_known_level(value):
    with pytest.raises(ValueError, match="ANTHROPIC_EFFORT"):
        Settings.from_env({"ANTHROPIC_EFFORT": value})


def test_cors_wildcard_is_rejected():
    with pytest.raises(ValueError, match="AGENT_CORS_ORIGINS"):
        Settings.from_env({"AGENT_CORS_ORIGINS": "*"})
