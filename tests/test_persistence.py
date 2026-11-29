from pathlib import Path

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from app.persistence import list_saves, load_story, reconstruct_messages, save_story
from app.state.schemas import Character, CharacterObject, Story, StoryEvent, World


def _make_story(title: str = "Test Story") -> Story:
    return Story(
        title=title,
        world=World(name="Eldoria", description="A misty archipelago"),
        characters=[CharacterObject(character=Character(name="Kael"))],
        summary="The journey begins.",
        events=[StoryEvent(turn=1, event="Kael found a map.")],
    )


class TestSaveLoadRoundTrip:
    def test_round_trip_preserves_state(self, tmp_path):
        story = _make_story()
        messages = [HumanMessage(content="hello"), AIMessage(content="welcome")]

        path = save_story(story, messages, phase="story", thread_id="t1", saves_dir=tmp_path)
        data = load_story(path)

        assert data["story_id"] == story.story_id
        assert data["title"] == "Test Story"
        assert data["phase"] == "story"
        assert data["turn"] == 1
        assert data["thread_id"] == "t1"

        restored = Story.model_validate(data["story"])
        assert restored.world.name == "Eldoria"
        assert restored.characters[0].character.name == "Kael"
        assert restored.events[0].event == "Kael found a map."

        restored_messages = reconstruct_messages(data["messages"])
        assert len(restored_messages) == 2
        assert isinstance(restored_messages[0], HumanMessage)
        assert isinstance(restored_messages[1], AIMessage)
        assert restored_messages[0].content == "hello"

    def test_save_overwrites_same_story(self, tmp_path):
        story = _make_story()
        save_story(
            story,
            [HumanMessage(content="first")],
            phase="story",
            thread_id="t1",
            saves_dir=tmp_path,
        )
        save_story(story, [], phase="story", thread_id="t1", saves_dir=tmp_path)

        files = list(tmp_path.glob("*.json"))
        assert len(files) == 1
        assert load_story(files[0])["turn"] == 0

    def test_save_creates_missing_dir(self, tmp_path):
        target = tmp_path / "nested" / "saves"
        path = save_story(_make_story(), [], phase="story", thread_id="t", saves_dir=target)
        assert path.exists()

    @pytest.mark.parametrize("failure", ["write", "replace"])
    def test_failed_save_preserves_last_version_and_can_retry(self, tmp_path, monkeypatch, failure):
        story = _make_story()
        path = save_story(story, [], phase="story", thread_id="t", saves_dir=tmp_path)
        original = path.read_bytes()
        updated = story.model_copy(update={"title": "New title"})

        def fail_write(payload, file, **kwargs):
            file.write('{"partial":')
            raise OSError("simulated write failure")

        def fail_replace(source, destination):
            assert source.parent == destination.parent
            assert load_story(source)["title"] == "New title"
            raise OSError("simulated replace failure")

        with monkeypatch.context() as patch:
            if failure == "write":
                patch.setattr("app.persistence.json.dump", fail_write)
            else:
                patch.setattr(Path, "replace", fail_replace)
            with pytest.raises(OSError, match=f"simulated {failure} failure"):
                save_story(updated, [], phase="story", thread_id="t", saves_dir=tmp_path)

        assert path.read_bytes() == original
        assert load_story(path)["title"] == story.title
        assert list(tmp_path.iterdir()) == [path]

        assert save_story(updated, [], phase="story", thread_id="t", saves_dir=tmp_path) == path
        assert load_story(path)["title"] == "New title"
        assert list(tmp_path.iterdir()) == [path]


class TestListSaves:
    def test_missing_dir_returns_empty(self, tmp_path):
        assert list_saves(tmp_path / "does_not_exist") == []

    def test_lists_sorted_newest_first(self, tmp_path):
        first = _make_story("First")
        second = _make_story("Second")
        save_story(first, [], phase="story", thread_id="a", saves_dir=tmp_path)
        save_story(second, [], phase="story", thread_id="b", saves_dir=tmp_path)

        saves = list_saves(tmp_path)
        assert len(saves) == 2
        assert saves[0]["saved_at"] >= saves[1]["saved_at"]
        assert {s["title"] for s in saves} == {"First", "Second"}

    def test_skips_corrupt_files(self, tmp_path):
        save_story(_make_story(), [], phase="story", thread_id="a", saves_dir=tmp_path)
        (tmp_path / "broken.json").write_text("{not valid json", encoding="utf-8")

        saves = list_saves(tmp_path)
        assert len(saves) == 1
