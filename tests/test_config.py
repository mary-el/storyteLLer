import pytest
import yaml
from pydantic import ValidationError

from app.config.load import load_app_config
from app.config.schema import AppConfig

MINIMAL_CONFIG = {
    "story_narrator": {"system_prompt": "narrate"},
    "story_update": {"archive_prompt": "archive"},
    "agents": {
        "character": {"instructions": "maintain characters"},
        "world": {"generation_instructions": "gen", "extraction_instructions": "ext"},
    },
}


class TestDefaultConfig:
    def test_default_yaml_loads_and_validates(self):
        config = load_app_config()
        assert isinstance(config, AppConfig)
        assert config.llm.get("model")
        assert config.story_narrator.system_prompt
        assert config.agents.character.instructions
        assert config.agents.world.generation_instructions

    def test_explicit_path(self, tmp_path):
        path = tmp_path / "config.yaml"
        path.write_text(yaml.safe_dump(MINIMAL_CONFIG), encoding="utf-8")
        config = load_app_config(path)
        assert config.story_narrator.system_prompt == "narrate"

    def test_env_var_path(self, tmp_path, monkeypatch):
        path = tmp_path / "config.yaml"
        path.write_text(yaml.safe_dump(MINIMAL_CONFIG), encoding="utf-8")
        monkeypatch.setenv("APP_CONFIG_PATH", str(path))
        config = load_app_config()
        assert config.story_narrator.system_prompt == "narrate"


class TestSchemaValidation:
    def test_defaults_applied(self):
        config = AppConfig.model_validate(MINIMAL_CONFIG)
        assert config.saves_dir == "saves"
        assert config.story_narrator.max_trim_tokens == 1000
        assert config.object_generator.max_trim_tokens == 8192
        assert config.greeting

    def test_missing_required_section_fails(self):
        broken = {k: v for k, v in MINIMAL_CONFIG.items() if k != "story_narrator"}
        with pytest.raises(ValidationError):
            AppConfig.model_validate(broken)

    def test_invalid_trim_tokens_fails(self):
        broken = {
            **MINIMAL_CONFIG,
            "story_narrator": {"system_prompt": "x", "max_trim_tokens": 0},
        }
        with pytest.raises(ValidationError):
            AppConfig.model_validate(broken)
