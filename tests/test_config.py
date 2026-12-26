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
    def test_default_yaml_loads_and_validates(self, monkeypatch):
        monkeypatch.delenv("APP_CONFIG_PATH", raising=False)
        config = load_app_config()
        assert isinstance(config, AppConfig)
        assert config.llm.get("model")
        assert config.story_narrator.system_prompt
        assert config.agents.character.instructions
        assert config.agents.world.generation_instructions
        assert config.image_generation is None

    def test_explicit_path(self, tmp_path):
        path = tmp_path / "config.yaml"
        path.write_text(yaml.safe_dump(MINIMAL_CONFIG), encoding="utf-8")
        config = load_app_config(path)
        assert config.story_narrator.system_prompt == "narrate"

    def test_legacy_event_history_length_is_ignored(self, tmp_path):
        update = {
            **MINIMAL_CONFIG["story_update"],
            "event_history_length": 7,
            "max_trim_tokens": 512,
        }
        path = tmp_path / "legacy.yaml"
        legacy = {**MINIMAL_CONFIG, "story_update": update}
        path.write_text(yaml.safe_dump(legacy), encoding="utf-8")

        config = load_app_config(path)
        assert config.story_update.max_trim_tokens == 512
        assert "event_history_length" not in config.story_update.model_dump()

    def test_env_var_path(self, tmp_path, monkeypatch):
        image_generation = {
            "model": "image-model",
            "world_prompt": "Paint {{a map}} of {{{world}}}.",
            "character_prompt": "Draw an ink portrait.",
        }
        custom_config = {**MINIMAL_CONFIG, "image_generation": image_generation}
        path = tmp_path / "config.yaml"
        path.write_text(yaml.safe_dump(custom_config), encoding="utf-8")
        monkeypatch.setenv("APP_CONFIG_PATH", str(path))
        config = load_app_config()
        assert config.story_narrator.system_prompt == "narrate"
        assert config.image_generation is not None
        assert config.image_generation.model_dump() == image_generation
        assert config.image_generation.world_prompt.format(world="Ithaca") == (
            "Paint {a map} of {Ithaca}."
        )

    def test_env_var_path_enables_image_generation_with_default_prompts(
        self, tmp_path, monkeypatch
    ):
        custom_config = {
            **MINIMAL_CONFIG,
            "image_generation": {"model": "gpt-image-2.5-sunburst"},
        }
        path = tmp_path / "config.yaml"
        path.write_text(yaml.safe_dump(custom_config), encoding="utf-8")
        monkeypatch.setenv("APP_CONFIG_PATH", str(path))
        settings = load_app_config().image_generation

        assert settings is not None
        assert settings.model == "gpt-image-2.5-sunburst"
        assert "{world}" in settings.world_prompt
        assert "{character}" in settings.character_prompt


class TestSchemaValidation:
    def test_defaults_applied(self):
        config = AppConfig.model_validate(MINIMAL_CONFIG)
        assert config.saves_dir == "saves"
        assert config.story_narrator.max_trim_tokens == 1000
        assert config.object_generator.max_trim_tokens == 8192
        assert config.greeting
        assert config.image_generation is None

    @pytest.mark.parametrize(
        ("settings", "field"),
        [
            ({}, "model"),
            ({"model": None}, "model"),
            ({"model": "image-model", "world_prompt": ["Paint a map."]}, "world_prompt"),
            ({"model": "image-model", "character_prompt": None}, "character_prompt"),
        ],
    )
    def test_invalid_image_generation_settings_fail(self, settings, field):
        with pytest.raises(ValidationError) as exc_info:
            AppConfig.model_validate({**MINIMAL_CONFIG, "image_generation": settings})
        assert [error["loc"] for error in exc_info.value.errors()] == [("image_generation", field)]

    @pytest.mark.parametrize("field", ["model", "world_prompt", "character_prompt"])
    @pytest.mark.parametrize("blank", ["", " \t\n"])
    def test_blank_image_generation_settings_fail(self, field, blank):
        settings = {"model": "image-model", field: blank}
        with pytest.raises(ValidationError) as exc_info:
            AppConfig.model_validate({**MINIMAL_CONFIG, "image_generation": settings})
        assert [error["loc"] for error in exc_info.value.errors()] == [("image_generation", field)]

    @pytest.mark.parametrize(
        ("field", "template"),
        [
            ("world_prompt", "{world.description}"),
            ("world_prompt", "{world[0]}"),
            ("world_prompt", "{world!r}"),
            ("world_prompt", "{world:>10}"),
            ("world_prompt", "{world:}"),
            ("world_prompt", "{world"),
            ("world_prompt", "world}"),
            ("world_prompt", "{character}"),
            ("world_prompt", "{}"),
            ("world_prompt", "{0}"),
            ("character_prompt", "{world}"),
        ],
    )
    def test_invalid_image_prompt_template_fails_on_config_load(self, tmp_path, field, template):
        settings = {"model": "image-model", field: template}
        path = tmp_path / "config.yaml"
        path.write_text(
            yaml.safe_dump({**MINIMAL_CONFIG, "image_generation": settings}), encoding="utf-8"
        )

        with pytest.raises(ValidationError) as exc_info:
            load_app_config(path)

        assert [error["loc"] for error in exc_info.value.errors()] == [("image_generation", field)]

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
