from app.persistence import find_save, save_story
from app.state.schemas import Story, World


def test_find_save_by_story_id(tmp_path):
    story = Story(title="Alpha", world=World(name="Alpha"))
    path = save_story(story, [], phase="story", thread_id="t1", saves_dir=tmp_path)
    assert find_save(tmp_path, story.story_id) == path


def test_find_save_unknown_or_traversal(tmp_path):
    save_story(Story(world=World()), [], phase="story", thread_id="t1", saves_dir=tmp_path)
    assert find_save(tmp_path, "missing") is None
    assert find_save(tmp_path, "../secrets") is None


def test_find_save_missing_dir(tmp_path):
    assert find_save(tmp_path / "nope", "x") is None
