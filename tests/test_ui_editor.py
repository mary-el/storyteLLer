import asyncio
from hashlib import sha256
from io import BytesIO

import pytest
from PIL import Image
from streamlit.testing.v1 import AppTest

from app import image_generation, images, persistence
from app.config import load_app_config
from app.config.schema import ImageGenerationConfig
from app.graph import Storyteller
from app.state.schemas import Character, CharacterObject, Story, World


def _page():
    from app.ui import main

    main()


@pytest.fixture
def storyteller(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.delenv("APP_CONFIG_PATH", raising=False)
    config = load_app_config().model_copy(update={"saves_dir": None})
    return Storyteller(config=config)


def _app(storyteller: Storyteller) -> AppTest:
    at = AppTest.from_function(_page, default_timeout=30)
    at.session_state.storyteller = storyteller
    at.session_state.thread_id = "t1"
    at.session_state.editor_open = True
    return at


def _load(storyteller: Storyteller, story: Story) -> None:
    save = {"story": story.model_dump(mode="json"), "messages": [], "phase": "story", "turn": 1}
    asyncio.run(storyteller.load(save, "1", "t1"))


def _story() -> Story:
    return Story(
        world=World(name="Ithaca", image="ithaca.png"),
        characters=[CharacterObject(character=Character(name="Odysseus", image="odysseus.png"))],
    )


def _current(storyteller: Storyteller) -> Story:
    state = asyncio.run(storyteller.get_state("1", "t1"))
    return Story.model_validate(state["story"])


def _download_frames(at):
    return [frame for frame in at.get("iframe") if "download=" in frame.proto.srcdoc]


def _button(at, label):
    return next(button for button in at.button if button.label == label)


def _png(color: str = "red") -> bytes:
    with Image.new("RGB", (2, 2), color) as image, BytesIO() as output:
        image.save(output, format="PNG")
        return output.getvalue()


def test_no_world_shows_hint(storyteller):
    at = _app(storyteller).run()
    assert not at.exception
    assert "No world yet" in at.caption[0].value


def test_edit_and_lock_world_field(storyteller):
    _load(storyteller, _story())
    at = _app(storyteller).run()
    assert not at.exception
    assert "Image" not in [field.label for field in at.text_area]
    assert at.file_uploader[0].disabled
    assert next(button for button in at.button if button.label == "Clear image").disabled

    at.text_input[0].set_value("New Ithaca")
    at.checkbox[0].check()
    _button(at, "Save world").click().run()
    assert not at.exception

    story = _current(storyteller)
    assert story.world.name == "New Ithaca"
    assert story.world.image == "ithaca.png"
    assert story.world_locked_fields == ["name"]
    assert story.characters[0].character.name == "Odysseus"


def test_world_save_failure_reports_the_in_memory_edit(storyteller, tmp_path, monkeypatch):
    storyteller.saves_dir = tmp_path
    story = _story()
    _load(storyteller, story)
    at = _app(storyteller).run()

    def disk_failure(*args, **kwargs):
        raise OSError("disk unavailable")

    with monkeypatch.context() as patch:
        patch.setattr(persistence, "save_story", disk_failure)
        at.file_uploader[0].upload("world.png", _png(), "image/png")
        at.text_input[0].set_value("New Ithaca")
        at.checkbox[0].check()
        _button(at, "Save world").click().run()

    assert not at.exception
    assert "in memory only" in at.warning[0].value
    assert not at.get("toast")
    edited = _current(storyteller)
    assert edited.world_locked_fields == ["name"]
    world = edited.world
    assert world.name == "New Ithaca"
    assert images.find_image(tmp_path, story.story_id, world.image)[0].read_bytes() == _png()

    _button(at, "Save world").click().run()
    assert not at.warning
    path = tmp_path / f"{story.story_id}.json"
    assert persistence.load_story(path)["story"] == edited.model_dump(mode="json")


def test_world_image_replace_and_clear_persists(storyteller, tmp_path):
    storyteller.saves_dir = tmp_path
    story = Story(world=World(name="Ithaca"))
    _load(storyteller, story)
    at = _app(storyteller).run()

    for color in ("red", "red", "blue"):
        at.file_uploader[0].upload("world.png", _png(color), "image/png")
        _button(at, "Save world").click().run()
        assert not at.exception
        assert _download_frames(at)
        assert at.file_uploader[0].value is None

    save_path = tmp_path / f"{story.story_id}.json"
    save = persistence.load_story(save_path)
    filename = save["story"]["world"]["image"]
    path, _ = images.find_image(tmp_path, story.story_id, filename)
    assert path.read_bytes() == _png("blue")
    assert len(list(path.parent.iterdir())) == 2

    asyncio.run(storyteller.load(save, "1", "t1"))
    at = _app(storyteller).run()
    assert _download_frames(at)
    at.text_input[0].set_value("New Ithaca")
    next(button for button in at.button if button.label == "Clear image").click().run()
    assert _download_frames(at)
    assert _current(storyteller).world == World(name="Ithaca", image=filename)
    assert at.text_input[0].value == "New Ithaca"
    next(button for button in at.button if button.label == "Undo clear").click().run()
    _button(at, "Save world").click().run()
    assert _current(storyteller).world == World(name="New Ithaca", image=filename)

    next(button for button in at.button if button.label == "Clear image").click().run()
    _button(at, "Save world").click().run()
    assert not _download_frames(at)
    assert persistence.load_story(save_path)["story"]["world"]["image"] is None
    assert path.exists()


@pytest.mark.parametrize("failure", ["invalid", "disk", "conflict", "oversized"])
def test_failed_world_image_edit_keeps_draft(storyteller, tmp_path, monkeypatch, failure):
    storyteller.saves_dir = tmp_path
    _load(storyteller, _story())
    at = _app(storyteller).run()
    assert any(caption.value == "Saved image unavailable." for caption in at.caption)
    data = _png()

    if failure == "invalid":
        data = b"not a PNG"
    elif failure == "disk":

        def fail_write(*args):
            raise OSError("disk unavailable")

        monkeypatch.setattr(images, "save_image", fail_write)
    elif failure == "oversized":
        data = bytes(images.MAX_IMAGE_BYTES + 1)

    at.file_uploader[0].upload("world.png", data, "image/png")
    at.text_input[0].set_value("New Ithaca")
    if failure == "conflict":
        next(button for button in at.button if button.label == "Clear image").click().run()
    _button(at, "Save world").click().run()
    assert at.error and not at.exception
    assert at.text_input[0].value == "New Ithaca"
    assert at.file_uploader[0].value is not None
    assert _current(storyteller).world == World(name="Ithaca", image="ithaca.png")
    assert not list(tmp_path.glob("*.json"))


def test_edit_character(storyteller):
    _load(storyteller, _story())
    at = _app(storyteller).run()

    character_name = next(t for t in at.text_input if t.value == "Odysseus")
    character_name.set_value("Ulysses")
    save = next(b for b in at.button if b.label == "Save character")
    save.click().run()
    assert not at.exception

    story = _current(storyteller)
    assert story.characters[0].character.name == "Ulysses"
    assert story.characters[0].character.image == "odysseus.png"
    assert story.world.name == "Ithaca"


def test_edit_character_image_keeps_other_records(storyteller, tmp_path):
    storyteller.saves_dir = tmp_path
    story = _story().add_character(Character(name="Circe"))
    _load(storyteller, story)
    at = _app(storyteller).run()
    character_id = story.characters[1].object_id

    at.file_uploader[2].upload("circe.png", _png(), "image/png")
    next(box for box in at.checkbox if f":{character_id}_name_" in box.key).check()
    saves = [button for button in at.button if button.label == "Save character"]
    saves[1].click().run()
    assert not at.exception
    assert at.file_uploader[2].value is None

    updated = _current(storyteller)
    assert updated.world == story.world
    assert updated.characters[0] == story.characters[0]
    assert updated.characters[1].locked_fields == ["name"]
    filename = updated.characters[1].character.image
    asset, _ = images.find_image(tmp_path, story.story_id, filename)
    assert asset.read_bytes() == _png()

    next(field for field in at.text_input if field.value == "Circe").set_value("Kirke")
    [button for button in at.button if button.label == "Save character"][1].click().run()
    character = _current(storyteller).characters[1].character
    assert character.name == "Kirke"
    assert character.image == filename

    next(
        button
        for button in at.button
        if button.label == "Clear image" and f":{character_id}:" in button.key
    ).click().run()
    assert _current(storyteller).characters[1].character.image == filename
    [button for button in at.button if button.label == "Save character"][1].click().run()
    saved = persistence.load_story(tmp_path / f"{story.story_id}.json")["story"]
    assert saved["characters"][1]["character"]["image"] is None
    assert saved["characters"][1]["locked_fields"] == ["name"]
    assert asset.exists()


def test_add_character(storyteller):
    _load(storyteller, _story())
    at = _app(storyteller).run()
    add = next(b for b in at.button if b.label == "Add character")
    assert not add.disabled
    add.click().run()
    assert not at.exception

    story = _current(storyteller)
    assert [c.character.name for c in story.characters] == ["Odysseus", "Unknown"]
    assert story.characters[1].character.inventory == "Empty"
    assert story.characters[1].object_id != story.characters[0].object_id
    assert story.world.name == "Ithaca"


def test_add_character_on_empty_cast(storyteller):
    _load(storyteller, Story(world=World(name="Ithaca")))
    at = _app(storyteller).run()
    assert "No characters yet" in at.caption[0].value
    next(b for b in at.button if b.label == "Add character").click().run()
    assert not at.exception

    story = _current(storyteller)
    assert len(story.characters) == 1
    assert story.characters[0].character.name == "Unknown"


def test_delete_character(storyteller):
    story = Story(
        world=World(name="Ithaca"),
        characters=[
            CharacterObject(object_id="hero", character=Character(name="Odysseus")),
            CharacterObject(object_id="witch", character=Character(name="Circe")),
        ],
    )
    _load(storyteller, story)
    at = _app(storyteller).run()
    delete = next(b for b in at.button if b.label == "Delete" and b.key == "delete_witch")
    assert not delete.disabled
    delete.click().run()
    assert not at.exception
    assert [c.object_id for c in _current(storyteller).characters] == ["hero", "witch"]
    assert any(c.value == "Delete Circe?" for c in at.caption)

    confirm = next(b for b in at.button if b.key == "confirm_delete_witch")
    confirm.click().run()
    assert not at.exception

    story = _current(storyteller)
    assert [c.object_id for c in story.characters] == ["hero"]
    assert story.world.name == "Ithaca"


def test_cancel_delete_keeps_character(storyteller):
    story = Story(
        world=World(name="Ithaca"),
        characters=[
            CharacterObject(object_id="hero", character=Character(name="Odysseus")),
            CharacterObject(object_id="witch", character=Character(name="Circe")),
        ],
    )
    _load(storyteller, story)
    at = _app(storyteller).run()
    next(b for b in at.button if b.key == "delete_witch").click().run()
    next(b for b in at.button if b.key == "cancel_delete_witch").click().run()
    assert not at.exception

    assert [c.object_id for c in _current(storyteller).characters] == ["hero", "witch"]
    assert not any(c.value == "Delete Circe?" for c in at.caption)
    assert any(b.key == "delete_witch" for b in at.button)


def _enable_generation(storyteller, monkeypatch, *results):
    """Turn on generation with a stubbed provider and record the prompts it receives."""
    calls: list[tuple[str, str]] = []
    queue = list(results) or [_png("green")]

    async def fake_generate(*, model, prompt, client=None):
        calls.append((model, prompt))
        result = queue[min(len(calls), len(queue)) - 1]
        if isinstance(result, Exception):
            raise result
        return result

    monkeypatch.setattr(image_generation, "generate_image", fake_generate)
    storyteller.config = storyteller.config.model_copy(
        update={"image_generation": ImageGenerationConfig(model="image-model")}
    )
    return calls


def _generate_story() -> Story:
    return Story(
        world=World(name="Ithaca", description="Rocky island"),
        characters=[
            CharacterObject(
                object_id="hero",
                character=Character(name="Odysseus", appearance="Weathered sailor"),
            )
        ],
    )


def test_generate_buttons_disabled_with_bundled_config(storyteller, tmp_path):
    storyteller.saves_dir = tmp_path
    _load(storyteller, _generate_story())
    at = _app(storyteller).run()
    buttons = [button for button in at.button if button.label == "Generate image"]
    assert len(buttons) == 2
    assert all(button.disabled for button in buttons)


def test_generate_buttons_disabled_without_storage(storyteller, monkeypatch):
    _enable_generation(storyteller, monkeypatch)
    _load(storyteller, _generate_story())
    at = _app(storyteller).run()
    buttons = [button for button in at.button if button.label == "Generate image"]
    assert len(buttons) == 2
    assert all(button.disabled for button in buttons)


def test_generate_world_image_attaches_and_refreshes_preview(storyteller, tmp_path, monkeypatch):
    storyteller.saves_dir = tmp_path
    calls = _enable_generation(storyteller, monkeypatch)
    _load(storyteller, _generate_story())
    at = _app(storyteller).run()

    generate = next(b for b in at.button if b.label == "Generate image")
    assert not generate.disabled
    assert generate.help == "The default prompt uses the last saved description."
    generate.click().run()
    assert not at.exception
    assert not at.error

    world = _current(storyteller).world
    assert world.image == f"{sha256(_png('green')).hexdigest()}.png"
    assert world.name == "Ithaca"
    assert _download_frames(at)
    model, prompt = calls[0]
    assert model == "image-model"
    assert "Description: Rocky island" in prompt
    saved = persistence.load_story(tmp_path / f"{_current(storyteller).story_id}.json")["story"]
    assert saved["world"]["image"] == world.image


def test_generate_world_image_keeps_draft_and_attachment_for_retry(
    storyteller, tmp_path, monkeypatch
):
    storyteller.saves_dir = tmp_path
    story = _generate_story()
    previous_image = images.save_image(tmp_path, story.story_id, _png("red"))
    story.world.image = previous_image
    calls = _enable_generation(
        storyteller, monkeypatch, image_generation.ImageProviderError("boom"), _png("green")
    )
    _load(storyteller, story)
    at = _app(storyteller).run()
    default = _prompt_area(at).value

    at.text_input[0].set_value("Draft Ithaca")
    at.checkbox[0].check()
    _prompt_area(at).set_value("A stormy harbor")
    _button(at, "Generate image").click().run()
    assert at.error and not at.exception
    assert _prompt_area(at).value == "A stormy harbor"
    assert at.text_input[0].value == "Draft Ithaca"
    assert at.checkbox[0].value
    assert _current(storyteller).world.image == previous_image
    assert not list(tmp_path.glob("*.json"))

    def disk_failure(*args, **kwargs):
        raise OSError("disk unavailable")

    monkeypatch.setattr(persistence, "save_story", disk_failure)
    _button(at, "Generate image").click().run()
    assert not at.exception and not at.error
    assert calls == [("image-model", "A stormy harbor")] * 2
    assert _current(storyteller).world.image == f"{sha256(_png('green')).hexdigest()}.png"
    assert any("in memory only" in warning.value for warning in at.warning)
    assert _prompt_area(at).value == default
    assert at.text_input[0].value == "Draft Ithaca"
    assert at.checkbox[0].value
    assert _current(storyteller).world_locked_fields == []
    assert not list(tmp_path.glob("*.json"))


def test_generate_conflicts_with_staged_upload(storyteller, tmp_path, monkeypatch):
    storyteller.saves_dir = tmp_path
    calls = _enable_generation(storyteller, monkeypatch)
    _load(storyteller, _generate_story())
    at = _app(storyteller).run()

    at.file_uploader[0].upload("world.png", _png(), "image/png")
    next(b for b in at.button if b.label == "Generate image").click().run()
    assert any("Resolve the staged image" in e.value for e in at.error)
    assert not at.exception
    assert calls == []
    assert _current(storyteller).world.image is None


def test_generate_character_image_targets_one_character(storyteller, tmp_path, monkeypatch):
    storyteller.saves_dir = tmp_path
    calls = _enable_generation(storyteller, monkeypatch)
    story = _generate_story().add_character(Character(name="Circe", appearance="Green-eyed"))
    _load(storyteller, story)
    at = _app(storyteller).run()

    buttons = [b for b in at.button if b.label == "Generate image"]
    # Index 0 is the world form; index 2 is the second character's form.
    buttons[2].click().run()
    assert not at.exception and not at.error

    updated = _current(storyteller)
    assert updated.characters[0].character.image is None
    assert updated.characters[1].character.image == f"{sha256(_png('green')).hexdigest()}.png"
    _, prompt = calls[0]
    assert "Appearance: Green-eyed" in prompt
    assert "Odysseus" not in prompt


def _prompt_area(at):
    return next(t for t in at.text_area if t.label == "Prompt for the next generated image")


def test_prompt_editor_is_prefilled_and_hidden_without_generation(storyteller, tmp_path):
    storyteller.saves_dir = tmp_path
    storyteller.config = storyteller.config.model_copy(update={"image_generation": None})
    _load(storyteller, _generate_story())
    at = _app(storyteller).run()
    assert not [t for t in at.text_area if t.label.startswith("Prompt for")]
    storyteller.saves_dir = None
    storyteller.config = storyteller.config.model_copy(
        update={"image_generation": ImageGenerationConfig(model="image-model")}
    )
    at = _app(storyteller).run()  # generation on, but nowhere to store the result
    assert not [t for t in at.text_area if t.label.startswith("Prompt for")]


def test_prompt_editor_prefills_default_and_generates_with_it(storyteller, tmp_path, monkeypatch):
    storyteller.saves_dir = tmp_path
    calls = _enable_generation(storyteller, monkeypatch)
    _load(storyteller, _generate_story())
    at = _app(storyteller).run()

    default = _prompt_area(at).value
    assert "Description: Rocky island" in default
    next(b for b in at.button if b.label == "Generate image").click().run()
    assert calls == [("image-model", default)]


def test_prompt_editor_custom_prompt_is_one_shot_and_not_saved(storyteller, tmp_path, monkeypatch):
    storyteller.saves_dir = tmp_path
    calls = _enable_generation(storyteller, monkeypatch)
    _load(storyteller, _generate_story())
    at = _app(storyteller).run()

    default = _prompt_area(at).value
    _prompt_area(at).set_value("A stormy harbor")
    _button(at, "Generate image").click().run()
    assert not at.exception and not at.error
    assert calls == [("image-model", "A stormy harbor")]
    assert _prompt_area(at).value == default

    _button(at, "Generate image").click().run()
    assert not at.exception and not at.error
    assert calls == [("image-model", "A stormy harbor"), ("image-model", default)]
    assert _current(storyteller).world.description == "Rocky island"
    assert "A stormy harbor" not in str(_current(storyteller).model_dump())


def test_prompt_editor_reset_restores_default(storyteller, tmp_path, monkeypatch):
    storyteller.saves_dir = tmp_path
    _enable_generation(storyteller, monkeypatch)
    _load(storyteller, _generate_story())
    at = _app(storyteller).run()
    default = _prompt_area(at).value

    _prompt_area(at).set_value("Something else")
    next(b for b in at.button if b.label == "Reset prompt").click().run()
    assert not at.exception
    assert _prompt_area(at).value == default


def test_prompt_editor_blank_prompt_skips_provider(storyteller, tmp_path, monkeypatch):
    storyteller.saves_dir = tmp_path
    calls = _enable_generation(storyteller, monkeypatch)
    _load(storyteller, _generate_story())
    at = _app(storyteller).run()

    _prompt_area(at).set_value("   ")
    next(b for b in at.button if b.label == "Generate image").click().run()
    assert any("Enter a prompt" in e.value for e in at.error)
    assert calls == []


def test_prompt_editor_character_prompt_targets_one_character(storyteller, tmp_path, monkeypatch):
    storyteller.saves_dir = tmp_path
    calls = _enable_generation(storyteller, monkeypatch)
    _load(storyteller, _generate_story())
    at = _app(storyteller).run()

    areas = [t for t in at.text_area if t.label == "Prompt for the next generated image"]
    assert len(areas) == 2  # world, then the one character
    default = areas[1].value
    assert "Appearance: Weathered sailor" in default
    areas[0].set_value("A stormy harbor")
    areas[1].set_value("Odysseus in armor")
    [b for b in at.button if b.label == "Generate image"][1].click().run()
    assert calls == [("image-model", "Odysseus in armor")]
    assert _current(storyteller).world.image is None
    areas = [t for t in at.text_area if t.label == "Prompt for the next generated image"]
    assert [area.value for area in areas] == ["A stormy harbor", default]

    [b for b in at.button if b.label == "Generate image"][1].click().run()
    assert not at.exception and not at.error
    assert calls == [("image-model", "Odysseus in armor"), ("image-model", default)]


def test_clickable_image_downloads_saved_file(storyteller, tmp_path):
    storyteller.saves_dir = tmp_path
    story = Story(
        world=World(name="New Ithaca"),
        characters=[CharacterObject(character=Character(name="Odysseus"))],
    )
    _load(storyteller, story)
    at = _app(storyteller).run()
    assert not _download_frames(at)

    at.file_uploader[0].upload("world.png", _png(), "image/png")
    _button(at, "Save world").click().run()
    assert not at.exception

    frames = _download_frames(at)
    assert len(frames) == 1
    html = frames[0].proto.srcdoc
    assert 'download="New_Ithaca.png"' in html
    assert "data:image/png;base64," in html
    filename = _current(storyteller).world.image
    assert images.read_image(tmp_path, story.story_id, filename) == (_png(), "image/png")


def test_clean_editor_returns_to_chat(storyteller):
    _load(storyteller, _generate_story())
    at = _app(storyteller).run()

    _button(at, "Back to Chat").click().run()
    assert not at.exception
    assert at.chat_input


def test_saving_world_keeps_character_draft_and_blocks_leaving(storyteller):
    _load(storyteller, _generate_story())
    at = _app(storyteller).run()
    at.text_input[0].set_value("New Ithaca")
    at.text_input[1].set_value("Draft Odysseus")

    _button(at, "Save world").click().run()
    assert _current(storyteller).world.name == "New Ithaca"
    assert _current(storyteller).characters[0].character.name == "Odysseus"
    _button(at, "Back to Chat").click().run()
    assert not at.exception and not at.chat_input
    _button(at, "Keep editing").click().run()
    assert at.text_input[1].value == "Draft Odysseus"

    _button(at, "Save character").click().run()
    _button(at, "Back to Chat").click().run()
    assert at.chat_input
    assert _current(storyteller).characters[0].character.name == "Draft Odysseus"


@pytest.mark.parametrize("change", ["text", "lock", "upload", "clear"])
def test_discarded_draft_is_gone_when_editor_reopens(storyteller, tmp_path, change):
    storyteller.saves_dir = tmp_path
    story = _story()
    _load(storyteller, story)
    at = _app(storyteller).run()

    if change == "text":
        at.text_input[0].set_value("Draft Ithaca")
    elif change == "lock":
        at.checkbox[0].check()
    elif change == "upload":
        at.file_uploader[0].upload("draft.png", _png(), "image/png")
    elif change == "clear":
        _button(at, "Clear image").click().run()

    _button(at, "Back to Chat").click().run()
    assert not at.exception and not at.chat_input
    _button(at, "Discard and leave").click().run()
    assert at.chat_input
    assert _current(storyteller) == story

    _button(at, "Edit world & characters").click().run()
    assert at.text_input[0].value == story.world.name
    assert not at.checkbox[0].value
    assert at.file_uploader[0].value is None
    _button(at, "Back to Chat").click().run()
    assert at.chat_input


def test_staged_clear_is_unsaved_until_saved(storyteller, tmp_path):
    storyteller.saves_dir = tmp_path
    _load(storyteller, _story())
    at = _app(storyteller).run()

    next(button for button in at.button if button.label == "Clear image").click().run()
    assert any(caption.value == "Image will be cleared when you save." for caption in at.caption)
    next(button for button in at.button if button.label == "Save world").click().run()
    assert not at.exception
    assert _current(storyteller).world.image is None
    _button(at, "Back to Chat").click().run()
    assert at.chat_input


def test_generate_warns_when_draft_differs_and_keeps_it(storyteller, tmp_path, monkeypatch):
    storyteller.saves_dir = tmp_path
    calls = _enable_generation(storyteller, monkeypatch)
    _load(storyteller, _generate_story())
    at = _app(storyteller).run()

    at.text_input[0].set_value("Draft Ithaca")
    next(button for button in at.button if button.label == "Generate image").click().run()
    assert not at.exception and not at.error
    warnings = [warning.value for warning in at.warning]
    assert "Your text and lock edits are still unsaved." in warnings
    assert calls and "Description: Rocky island" in calls[0][1]
    assert "Draft Ithaca" not in calls[0][1]
    assert at.text_input[0].value == "Draft Ithaca"
    assert _current(storyteller).world.name == "Ithaca"
    assert _current(storyteller).world.image is not None
    _button(at, "Back to Chat").click().run()
    assert _button(at, "Keep editing")


def test_generate_for_a_removed_character_reports_it(storyteller, tmp_path, monkeypatch):
    storyteller.saves_dir = tmp_path
    calls = _enable_generation(storyteller, monkeypatch)
    _load(storyteller, _generate_story())
    at = _app(storyteller).run()
    stale = asyncio.run(storyteller.get_session_view("1", "t1"))
    asyncio.run(storyteller.remove_character("hero", "1", "t1"))

    async def stale_view(*args, **kwargs):
        return stale

    # The form was rendered before another client removed the character.
    monkeypatch.setattr(storyteller, "get_session_view", stale_view)
    [b for b in at.button if b.label == "Generate image"][1].click().run()

    assert not at.exception
    assert [error.value for error in at.error] == ["This character is no longer in the story."]
    assert calls == []


def test_prompt_edit_is_not_an_unsaved_story_change(storyteller, tmp_path, monkeypatch):
    storyteller.saves_dir = tmp_path
    _enable_generation(storyteller, monkeypatch)
    _load(storyteller, _generate_story())
    at = _app(storyteller).run()

    _prompt_area(at).set_value("A stormy harbor")
    _button(at, "Back to Chat").click().run()
    assert not at.exception and at.chat_input


def test_read_image_missing_returns_none(tmp_path):
    assert images.read_image(tmp_path, "story", "0" * 64 + ".png") is None
    assert images.read_image(tmp_path, "story", "../escape.png") is None
