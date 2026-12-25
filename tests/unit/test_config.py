from pathlib import Path

import pytest

from codebase_rag.config import Settings, load_settings
from codebase_rag.errors import ConfigError


def test_model_defaults_are_safe_for_offline_use():
    settings = Settings.model_validate({})
    assert settings.llm.provider == "extractive"
    assert settings.embeddings.provider == "hashing"


def test_toml_file_is_read(tmp_path: Path):
    config = tmp_path / "settings.toml"
    config.write_text("[retrieval]\ntop_k = 9\n", encoding="utf-8")
    settings = load_settings(config_path=config, env={})
    assert settings.retrieval.top_k == 9


def test_env_overrides_take_precedence_over_toml(tmp_path: Path):
    config = tmp_path / "settings.toml"
    config.write_text('[llm]\nprovider = "extractive"\n', encoding="utf-8")
    settings = load_settings(config_path=config, env={"RAG_LLM__PROVIDER": "openai"})
    assert settings.llm.provider == "openai"


def test_env_list_override_is_parsed_as_json():
    settings = load_settings(
        config_path=None,
        env={"RAG_INGESTION__EXCLUDE_DIRS": '["vendor", "tmp"]'},
    )
    assert settings.ingestion.exclude_dirs == ["vendor", "tmp"]


def test_numeric_env_values_are_coerced(tmp_path: Path):
    settings = load_settings(config_path=None, env={"RAG_RETRIEVAL__TOP_K": "4"})
    assert settings.retrieval.top_k == 4


def test_unknown_keys_are_rejected(tmp_path: Path):
    config = tmp_path / "settings.toml"
    config.write_text("[retrieval]\ntopk = 3\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="invalid configuration"):
        load_settings(config_path=config, env={})


def test_secrets_are_read_from_environment_only(tmp_path: Path):
    settings = load_settings(
        config_path=None,
        env={"OPENAI_API_KEY": "sk-test-123", "RAG_API_KEY": "local-key"},
    )
    assert settings.secrets.openai_api_key is not None
    assert settings.secrets.openai_api_key.get_secret_value() == "sk-test-123"
    # SecretStr must never leak through repr or dumps.
    assert "sk-test-123" not in repr(settings)
    assert "sk-test-123" not in settings.model_dump_json()


def test_secrets_in_config_file_are_rejected(tmp_path: Path):
    config = tmp_path / "settings.toml"
    config.write_text('[secrets]\napi_key = "oops"\n', encoding="utf-8")
    with pytest.raises(ConfigError, match="environment variables"):
        load_settings(config_path=config, env={})


def test_explicit_missing_config_file_is_an_error(tmp_path: Path):
    with pytest.raises(ConfigError, match="not found"):
        load_settings(config_path=tmp_path / "nope.toml", env={})


def test_invalid_toml_is_reported(tmp_path: Path):
    config = tmp_path / "settings.toml"
    config.write_text("[retrieval\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="invalid TOML"):
        load_settings(config_path=config, env={})


def test_out_of_range_values_are_rejected(tmp_path: Path):
    with pytest.raises(ConfigError):
        load_settings(config_path=None, env={"RAG_RETRIEVAL__TOP_K": "0"})


def test_malformed_json_override_is_rejected():
    with pytest.raises(ConfigError, match="expected JSON"):
        load_settings(config_path=None, env={"RAG_INGESTION__EXCLUDE_DIRS": "[oops"})


def test_shipped_default_config_is_valid():
    from tests.support import PROJECT_ROOT

    settings = load_settings(config_path=PROJECT_ROOT / "config" / "settings.toml", env={})
    assert settings.app.default_repo == "local/sample_repo"
