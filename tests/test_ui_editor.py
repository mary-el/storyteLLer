import asyncio

import pytest
from streamlit.testing.v1 import AppTest

from app import persistence
from app.config import load_app_config
from app.graph import Storyteller
from app.state.schemas import Character, CharacterObject, Story, World


def _page():
    from app.ui_editor import render

    render()


@pytest.fixture
def storyteller(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    config = load_app_config().model_copy(update={"saves_dir": None})
    return Storyteller(config=config)


def _app(storyteller: Storyteller) -> AppTest:
    at = AppTest.from_function(_page, default_timeout=30)
    at.session_state.storyteller = storyteller
    at.session_state.user_id = "1"
    at.session_state.thread_id = "t1"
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


def test_no_world_shows_hint(storyteller):
    at = _app(storyteller).run()
    assert not at.exception
    assert "No world yet" in at.caption[0].value


def test_edit_and_lock_world_field(storyteller):
    _load(storyteller, _story())
    at = _app(storyteller).run()
    assert not at.exception
    assert "Image" not in [field.label for field in at.text_area]

    at.text_input[0].set_value("New Ithaca")
    at.checkbox[0].check()
    at.button[0].click().run()  # "Save world" is the first button on the page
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
        at.text_input[0].set_value("New Ithaca")
        at.button[0].click().run()

    assert not at.exception
    assert "in memory only" in at.warning[0].value
    assert not at.get("toast")
    assert _current(storyteller).world.name == "New Ithaca"

    at.button[0].click().run()
    assert not at.warning
    path = tmp_path / f"{story.story_id}.json"
    assert persistence.load_story(path)["story"]["world"]["name"] == "New Ithaca"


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
