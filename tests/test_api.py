import asyncio
import json
from contextlib import contextmanager
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

import httpx
import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, HumanMessage
from langchain_openai import ChatOpenAI
from openai import AsyncOpenAI
from PIL import Image

from app import persistence
from app.api import create_app
from app.config import load_app_config
from app.config.schema import ImageGenerationConfig
from app.graph import Storyteller
from app.image_generation import ImageProviderError, ImageTimeoutError, InvalidImageResult
from app.state.schemas import Character, CharacterObject, Story, StoryEvent, TurnSummary, World
from app.utils import STRUCTURED_OUTPUT_ERROR, StoryResponse


@pytest.fixture
def storyteller(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")

    async def fake_invoke_structured(llm, schema, messages, *args, **kwargs):
        return StoryResponse(response="The fog lifts.", character_commands=[], add_event=False)

    monkeypatch.setattr("app.graph.invoke_structured", fake_invoke_structured)
    config = load_app_config().model_copy(update={"saves_dir": str(tmp_path)})
    return Storyteller(config=config)


@pytest.fixture
def app(storyteller):
    return create_app(storyteller)


@pytest.fixture
def client(app):
    return TestClient(app)


@contextmanager
def _limit_checkpoint_reads(storyteller: Storyteller):
    """Allow one read for the current state and one for the committed result."""
    graph = storyteller.graph
    with patch.object(graph, "aget_state", wraps=graph.aget_state) as reads:
        yield
    assert reads.await_count <= 2


@pytest.fixture
def saved_story(storyteller):
    story = Story(title="Alpha", world=World(name="Eldoria"))
    messages = [HumanMessage(content="hi"), AIMessage(content="Welcome to Eldoria.")]
    persistence.save_story(story, messages, "story", "old-thread", storyteller.saves_dir)
    return story


def _parse_sse(text: str) -> list[tuple[str, dict]]:
    events = []
    for block in text.strip().split("\n\n"):
        lines = dict(line.split(": ", 1) for line in block.splitlines())
        events.append((lines["event"], json.loads(lines["data"])))
    return events


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_root_redirects_to_docs(client):
    resp = client.get("/", follow_redirects=False)
    assert resp.status_code == 307
    assert resp.headers["location"] == "/docs"


def test_create_thread_returns_greeting(client, storyteller):
    resp = client.post("/threads")
    assert resp.status_code == 201
    body = resp.json()
    assert body["greeting"] == storyteller.config.greeting.strip()

    state = client.get(f"/threads/{body['thread_id']}/state").json()
    assert state["phase"] == "world"
    [message] = state["messages"]
    assert message["role"] == "assistant"
    assert message["content"] == body["greeting"]
    assert message["id"]


def test_user_id_header(client, storyteller, monkeypatch):
    seen = []
    original_init = storyteller.init

    async def spy_init(user_id, thread_id=None):
        seen.append(user_id)
        return await original_init(user_id, thread_id)

    monkeypatch.setattr(storyteller, "init", spy_init)
    client.post("/threads", headers={"X-User-Id": "alice"})
    client.post("/threads")
    assert seen == ["alice", "1"]


def test_unknown_thread_404(client, app):
    assert client.get("/threads/nope/state").status_code == 404
    assert client.post("/threads/nope/turns", json={"message": "hi"}).status_code == 404
    response = client.post("/threads/nope/rewind", json={"user_message_id": "msg-1"})
    assert response.status_code == 404
    assert response.json()["detail"] == "Thread 'nope' not found"
    assert "nope" not in app.state.thread_locks


def test_empty_message_rejected(client):
    thread_id = client.post("/threads").json()["thread_id"]
    assert client.post(f"/threads/{thread_id}/turns", json={"message": ""}).status_code == 422


def test_list_saves_hides_path(client, saved_story):
    saves = client.get("/saves").json()
    assert len(saves) == 1
    assert saves[0]["story_id"] == saved_story.story_id
    assert saves[0]["title"] == "Alpha"
    assert "path" not in saves[0]


def test_resume_unknown_save_404(client):
    assert client.post("/saves/missing/resume").status_code == 404


def test_resume_then_streamed_turn(client, saved_story):
    resumed = client.post(f"/saves/{saved_story.story_id}/resume").json()
    thread_id = resumed["thread_id"]
    assert thread_id != "old-thread"
    assert resumed["state"]["phase"] == "story"
    assert resumed["state"]["turn"] == 1
    assert resumed["state"]["story"]["world"]["name"] == "Eldoria"

    resp = client.post(f"/threads/{thread_id}/turns", json={"message": "look around"})
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/event-stream")
    events = _parse_sse(resp.text)
    assert [name for name, _ in events] == ["node", "node", "message", "done"]
    assert [data["node"] for name, data in events if name == "node"] == ["story", "finalize_turn"]
    assert events[2][1]["text"] == "The fog lifts."

    state = client.get(f"/threads/{thread_id}/state").json()
    assert state["turn"] == 2
    last = state["messages"][-1]
    assert last["role"] == "assistant"
    assert last["content"] == "The fog lifts."
    assert last["id"]

    saves = client.get("/saves").json()
    assert saves[0]["turn"] == 2


def test_failed_narration_leaves_story_and_save_intact_until_retry(
    client, storyteller, saved_story, monkeypatch
):
    outcomes = iter(
        [RuntimeError("provider unavailable"), StoryResponse(response="The fog lifts.")]
    )

    async def narrate(llm, schema, messages):
        outcome = next(outcomes)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr("app.graph.invoke_structured", narrate)
    resumed = client.post(f"/saves/{saved_story.story_id}/resume").json()
    thread_url = f"/threads/{resumed['thread_id']}"
    save_path = storyteller.saves_dir / f"{saved_story.story_id}.json"
    previous_save = save_path.read_bytes()
    submission = {"message": "look around"}

    failed = client.post(f"{thread_url}/turns", json=submission)
    events = _parse_sse(failed.text)
    assert failed.status_code == 200
    assert events[-2:] == [
        ("error", {"type": "error", "text": STRUCTURED_OUTPUT_ERROR}),
        ("done", {}),
    ]
    assert all(data.get("node") != "finalize_turn" for _, data in events)
    assert client.get(f"{thread_url}/state").json() == resumed["state"]
    assert save_path.read_bytes() == previous_save

    retried = client.post(f"{thread_url}/turns", json=submission)
    assert _parse_sse(retried.text)[-2][0] == "message"
    state = client.get(f"{thread_url}/state").json()
    assert state["turn"] == resumed["state"]["turn"] + 1
    assert [(row["role"], row["content"]) for row in state["messages"][-2:]] == [
        ("user", "look around"),
        ("assistant", "The fog lifts."),
    ]
    [summary] = state["story"]["turn_summaries"]
    assert summary["turn"] == state["turn"]
    assert summary["user_message_id"] == state["messages"][-2]["id"]
    assert persistence.load_story(save_path)["story"] == state["story"]


def test_save_warning_keeps_changes_in_memory_until_a_later_save(
    client, storyteller, saved_story, monkeypatch
):
    resumed = client.post(f"/saves/{saved_story.story_id}/resume").json()
    thread = f"/threads/{resumed['thread_id']}"
    user_message_id = resumed["state"]["messages"][0]["id"]
    path = storyteller.saves_dir / f"{saved_story.story_id}.json"
    previous = path.read_bytes()

    def disk_failure(*args, **kwargs):
        raise OSError("disk unavailable")

    with monkeypatch.context() as patch:
        patch.setattr(persistence, "save_story", disk_failure)
        rewound = client.post(f"{thread}/rewind", json={"user_message_id": user_message_id})
        assert rewound.status_code == 200
        state = rewound.json()
        warning = state.pop("save_warning")
        assert "in memory only" in warning
        assert state["messages"] == []
        assert state == client.get(f"{thread}/state").json()
        assert path.read_bytes() == previous

        edited = client.patch(f"{thread}/world", json={"world": {"name": "New Eldoria"}})
        assert edited.status_code == 200
        assert edited.json()["save_warning"] == warning
        assert edited.json()["story"]["world"]["name"] == "New Eldoria"

        turn = client.post(f"{thread}/turns", json={"message": "look around"})
        kind, reply = _parse_sse(turn.text)[-2]
        assert kind == "message"
        assert reply["text"] == "The fog lifts."
        assert reply["save_warning"] == edited.json()["save_warning"]
        assert path.read_bytes() == previous

    turn = client.post(f"{thread}/turns", json={"message": "go ashore"})
    assert "save_warning" not in _parse_sse(turn.text)[-2][1]
    saved = persistence.load_story(path)
    assert saved["story"]["world"]["name"] == "New Eldoria"
    assert saved["turn"] == 2

    monkeypatch.setattr(storyteller, "saves_dir", None)
    edited = client.patch(f"{thread}/world", json={"world": {"name": "Memory only world"}})
    assert edited.status_code == 200
    assert "save_warning" not in edited.json()
    assert persistence.load_story(path) == saved


def test_concurrent_turn_409(app, client):
    thread_id = client.post("/threads").json()["thread_id"]
    lock = asyncio.Lock()
    asyncio.run(lock.acquire())
    app.state.thread_locks[thread_id] = lock
    resp = client.post(f"/threads/{thread_id}/turns", json={"message": "hi"})
    assert resp.status_code == 409


def test_rewind_drops_later_messages_and_keeps_world(client, storyteller):
    story = Story(
        title="Fog",
        summary="The fog lifts.",
        world=World(name="Ithaca", image="ithaca.png"),
        characters=[
            CharacterObject(
                object_id="hero", character=Character(name="Odysseus", image="odysseus.png")
            )
        ],
        events=[
            StoryEvent(turn=1, event="Set sail."),
            StoryEvent(turn=2, event="Fog rolled in."),
        ],
        turn_summaries=[
            TurnSummary(turn=1, summary="A voyage", title="Voyage", user_message_id="msg-1"),
            TurnSummary(turn=2, summary="The fog lifts.", title="Fog", user_message_id="msg-2"),
        ],
    )
    messages = [
        HumanMessage(content="look", id="msg-1"),
        AIMessage(content="You look.", id="ai-1"),
        HumanMessage(content="go north", id="msg-2"),
        AIMessage(content="The fog lifts.", id="ai-2"),
    ]
    persistence.save_story(story, messages, "story", "old-thread", storyteller.saves_dir)
    thread_id = _resume(client, story.story_id)

    missing = client.post(f"/threads/{thread_id}/rewind", json={"user_message_id": "missing"})
    assert missing.status_code == 404
    assistant = client.post(f"/threads/{thread_id}/rewind", json={"user_message_id": "ai-2"})
    assert assistant.status_code == 404

    with _limit_checkpoint_reads(storyteller):
        resp = client.post(f"/threads/{thread_id}/rewind", json={"user_message_id": "msg-2"})
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("application/json")
    state = resp.json()
    assert state == client.get(f"/threads/{thread_id}/state").json()
    saved = persistence.load_story(storyteller.saves_dir / f"{story.story_id}.json")
    assert saved["story"] == state["story"]
    assert saved["turn"] == state["turn"]
    assert state["turn"] == 1
    assert state["messages"] == [
        {"role": "user", "content": "look", "id": "msg-1"},
        {"role": "assistant", "content": "You look.", "id": "ai-1"},
    ]
    assert state["story"]["summary"] == "A voyage"
    assert state["story"]["events"] == [StoryEvent(turn=1, event="Set sail.").model_dump()]
    assert state["story"]["world"]["name"] == "Ithaca"
    assert state["story"]["world"]["image"] == "ithaca.png"
    assert state["story"]["characters"][0]["character"]["name"] == "Odysseus"
    assert state["story"]["characters"][0]["character"]["image"] == "odysseus.png"
    assert state["story"]["turn_summaries"] == [
        {"turn": 1, "summary": "A voyage", "title": "Voyage", "user_message_id": "msg-1"}
    ]


def test_rewind_409_when_turn_in_progress(app, client):
    thread_id = client.post("/threads").json()["thread_id"]
    lock = asyncio.Lock()
    asyncio.run(lock.acquire())
    app.state.thread_locks[thread_id] = lock
    resp = client.post(f"/threads/{thread_id}/rewind", json={"user_message_id": "msg-1"})
    assert resp.status_code == 409


def test_lock_released_after_turn(app, client, saved_story):
    thread_id = client.post(f"/saves/{saved_story.story_id}/resume").json()["thread_id"]
    client.post(f"/threads/{thread_id}/turns", json={"message": "one"})
    assert not app.state.thread_locks[thread_id].locked()
    resp = client.post(f"/threads/{thread_id}/turns", json={"message": "two"})
    assert resp.status_code == 200


@pytest.fixture
def saved_cast(storyteller):
    story = Story(
        title="Alpha",
        world=World(name="Eldoria", description="Old shores", image="eldoria.png"),
        summary="A voyage",
        events=[StoryEvent(turn=1, event="Left Troy")],
        characters=[
            CharacterObject(
                object_id="hero", character=Character(name="Odysseus", image="odysseus.png")
            ),
            CharacterObject(object_id="witch", character=Character(name="Circe")),
        ],
    )
    messages = [HumanMessage(content="hi"), AIMessage(content="Welcome to Eldoria.")]
    persistence.save_story(story, messages, "story", "old-thread", storyteller.saves_dir)
    return story


def _resume(client, story_id: str) -> str:
    return client.post(f"/saves/{story_id}/resume").json()["thread_id"]


def test_resume_includes_image_references(client, saved_cast):
    resumed = client.post(f"/saves/{saved_cast.story_id}/resume").json()
    state = client.get(f"/threads/{resumed['thread_id']}/state").json()
    assert state == resumed["state"]
    story = state["story"]
    assert story["world"]["image"] == "eldoria.png"
    assert story["characters"][0]["character"]["image"] == "odysseus.png"


def _image_bytes(image_format="PNG", color="red", *, size=(2, 2), mode="RGB"):
    with BytesIO() as output:
        with Image.new(mode, size, color) as image:
            image.save(output, format=image_format)
        return output.getvalue()


@pytest.mark.parametrize(
    ("target", "image_format", "extension", "media_type"),
    [
        ("world", "PNG", "png", "image/png"),
        ("characters/hero", "WEBP", "webp", "image/webp"),
        ("world", "JPEG", "jpg", "image/jpeg"),
    ],
)
def test_put_image_replaces_attachment_and_survives_resume(
    client, storyteller, saved_cast, target, image_format, extension, media_type
):
    thread_id = _resume(client, saved_cast.story_id)
    url = f"/threads/{thread_id}/{target}/image"
    folder = storyteller.saves_dir / f"{saved_cast.story_id}.images"
    original_state = client.get(f"/threads/{thread_id}/state").json()["story"]

    for color in ("red", "blue"):
        data = _image_bytes(image_format, color)
        filename = f"{sha256(data).hexdigest()}.{extension}"
        response = client.put(url, files={"file": ("../untrusted.gif", data, "image/gif")})
        assert response.status_code == 200
        assert "save_warning" not in response.json()
        assert (folder / filename).read_bytes() == data
        if target == "world":
            original_state["world"]["image"] = filename
        else:
            original_state["characters"][0]["character"]["image"] = filename
        assert response.json()["story"] == original_state
        fetched = client.get(url)
        assert fetched.status_code == 200
        assert fetched.headers["content-type"] == media_type
        assert fetched.content == data

    resumed = client.post(f"/saves/{saved_cast.story_id}/resume")
    assert resumed.json()["state"]["story"] == original_state
    new_thread = resumed.json()["thread_id"]
    assert client.get(f"/threads/{new_thread}/{target}/image").content == data
    assert len(list(folder.iterdir())) == 2


@pytest.mark.parametrize("outside_folder", [False, True], ids=["missing-file", "outside-folder"])
def test_get_image_rejects_unavailable_file(client, storyteller, saved_cast, outside_folder):
    data = _image_bytes()
    filename = f"{sha256(data).hexdigest()}.png"
    save_path = storyteller.saves_dir / f"{saved_cast.story_id}.json"
    save = persistence.load_story(save_path)
    save["story"]["world"]["image"] = f"../{filename}" if outside_folder else filename
    if outside_folder:
        (storyteller.saves_dir / f"{saved_cast.story_id}.images").mkdir()
        (storyteller.saves_dir / filename).write_bytes(data)
    asyncio.run(storyteller.load(save, "1", "test-thread"))

    assert client.get("/threads/test-thread/world/image").status_code == 404
    assert client.get("/threads/test-thread/characters/witch/image").status_code == 404
    assert client.get("/threads/test-thread/characters/missing/image").status_code == 404


@pytest.mark.parametrize("target", ["world", "characters/hero"])
def test_delete_image_clears_attachment_but_keeps_file(client, storyteller, saved_cast, target):
    thread_id = _resume(client, saved_cast.story_id)
    url = f"/threads/{thread_id}/{target}/image"
    data = _image_bytes()
    uploaded = client.put(url, files={"file": ("image.png", data, "image/png")})
    assert uploaded.status_code == 200
    expected_story = uploaded.json()["story"]
    record = (
        expected_story["world"]
        if target == "world"
        else expected_story["characters"][0]["character"]
    )
    folder = storyteller.saves_dir / f"{saved_cast.story_id}.images"
    path = folder / record["image"]
    record["image"] = None

    for _ in range(2):
        cleared = client.delete(url)
        assert cleared.status_code == 200
        assert cleared.json()["story"] == expected_story
    assert client.get(url).status_code == 404
    assert path.read_bytes() == data

    resumed = client.post(f"/saves/{saved_cast.story_id}/resume").json()
    assert resumed["state"]["story"] == expected_story
    assert client.get(f"/threads/{resumed['thread_id']}/{target}/image").status_code == 404


def _animated_png():
    with Image.new("1", (2, 2)) as first, Image.new("1", (2, 2), 1) as second, BytesIO() as output:
        first.save(output, format="PNG", save_all=True, append_images=[second])
        return output.getvalue()


@pytest.mark.parametrize(
    ("file_contents", "status"),
    [
        pytest.param(lambda: [b"not an image"], 422, id="invalid"),
        pytest.param(lambda: [_image_bytes()[:40]], 422, id="truncated"),
        pytest.param(lambda: [bytes(10 * 1024 * 1024 + 1)], 413, id="oversized-file"),
        pytest.param(lambda: [bytes(11 * 1024 * 1024)], 413, id="oversized-request"),
        pytest.param(
            lambda: [_image_bytes(size=(5000, 4001), mode="1", color=0)], 422, id="pixel-limit"
        ),
        pytest.param(lambda: [_animated_png()], 422, id="animated"),
        pytest.param(lambda: [_image_bytes()] * 2, 422, id="duplicate-part"),
    ],
)
def test_put_invalid_image_leaves_attachment_untouched(
    client, storyteller, saved_cast, file_contents, status
):
    thread_id = _resume(client, saved_cast.story_id)
    files = [("file", ("world.png", content, "image/png")) for content in file_contents()]

    response = client.put(f"/threads/{thread_id}/world/image", files=files)

    assert response.status_code == status
    state = client.get(f"/threads/{thread_id}/state").json()
    assert state["story"]["world"]["image"] == "eldoria.png"
    assert not (storyteller.saves_dir / f"{saved_cast.story_id}.images").exists()


def test_put_image_with_unavailable_target_or_edit_lock(app, client, storyteller, saved_cast):
    thread_id = _resume(client, saved_cast.story_id)
    base = f"/threads/{thread_id}"
    files = {"file": ("world.png", _image_bytes(), "image/png")}
    assert client.put(f"{base}/world/image").status_code == 422
    assert client.put("/threads/missing/world/image", files=files).status_code == 404
    assert client.put(f"{base}/characters/missing/image", files=files).status_code == 404
    assert client.delete(f"{base}/characters/missing/image").status_code == 404
    lock = asyncio.Lock()
    asyncio.run(lock.acquire())
    app.state.thread_locks[thread_id] = lock
    assert client.put(f"{base}/world/image", files=files).status_code == 409
    assert client.delete(f"{base}/world/image").status_code == 409
    lock.release()
    storyteller.saves_dir = None
    assert client.put(f"{base}/world/image", files=files).status_code == 409


def test_put_image_write_failure_preserves_reference(client, storyteller, saved_cast, monkeypatch):
    thread_id = _resume(client, saved_cast.story_id)

    def fail_replace(*args, **kwargs):
        raise OSError("disk unavailable")

    with monkeypatch.context() as patch:
        patch.setattr(Path, "replace", fail_replace)
        response = client.put(
            f"/threads/{thread_id}/world/image",
            files={"file": ("world.png", _image_bytes(), "image/png")},
        )

    assert response.status_code == 500
    state = client.get(f"/threads/{thread_id}/state").json()
    assert state["story"]["world"]["image"] == "eldoria.png"
    folder = storyteller.saves_dir / f"{saved_cast.story_id}.images"
    assert list(folder.iterdir()) == []


def test_put_image_retries_after_autosave_failure(client, storyteller, saved_cast, monkeypatch):
    thread_id = _resume(client, saved_cast.story_id)
    url = f"/threads/{thread_id}/world/image"
    files = {"file": ("world.png", _image_bytes(), "image/png")}

    def fail_save(*args, **kwargs):
        raise OSError("disk unavailable")

    with monkeypatch.context() as patch:
        patch.setattr(persistence, "save_story", fail_save)
        result = client.put(url, files=files).json()

    assert result["save_warning"]
    folder = storyteller.saves_dir / f"{saved_cast.story_id}.images"
    assert (folder / result["story"]["world"]["image"]).exists()
    retry = client.put(url, files=files)
    assert retry.status_code == 200
    assert "save_warning" not in retry.json()
    assert len(list(folder.iterdir())) == 1
    saved = persistence.load_story(storyteller.saves_dir / f"{saved_cast.story_id}.json")
    assert saved["story"]["world"]["image"] == result["story"]["world"]["image"]


def test_patch_world_replaces_world_and_saves(client, storyteller, saved_cast):
    thread_id = _resume(client, saved_cast.story_id)
    with _limit_checkpoint_reads(storyteller):
        resp = client.patch(
            f"/threads/{thread_id}/world",
            json={
                "world": {"name": "New Eldoria", "image": "untrusted.png"},
                "world_locked_fields": ["name"],
            },
        )
    assert resp.status_code == 200
    assert resp.json() == client.get(f"/threads/{thread_id}/state").json()
    story = resp.json()["story"]
    assert story["world"]["name"] == "New Eldoria"
    assert story["world"]["description"] == "Unknown"
    assert story["world_locked_fields"] == ["name"]
    assert story["summary"] == "A voyage"
    assert story["events"] == [StoryEvent(turn=1, event="Left Troy").model_dump()]
    assert [c["character"]["name"] for c in story["characters"]] == ["Odysseus", "Circe"]

    saved = persistence.load_story(storyteller.saves_dir / f"{saved_cast.story_id}.json")
    assert saved["story"]["world"]["name"] == "New Eldoria"
    assert saved["story"]["world"]["image"] == "eldoria.png"
    assert saved["story"]["world_locked_fields"] == ["name"]


def test_patch_character_replaces_one_character(client, storyteller, saved_cast):
    thread_id = _resume(client, saved_cast.story_id)
    with _limit_checkpoint_reads(storyteller):
        resp = client.patch(
            f"/threads/{thread_id}/characters/hero",
            json={
                "character": {"name": "Ulysses", "image": "other.png"},
                "locked_fields": ["name"],
            },
        )
    assert resp.status_code == 200
    assert resp.json() == client.get(f"/threads/{thread_id}/state").json()
    story = resp.json()["story"]
    hero, witch = story["characters"]
    assert hero["object_id"] == "hero"
    assert hero["character"]["name"] == "Ulysses"
    assert hero["character"]["appearance"] == "Unknown"
    assert hero["character"]["image"] == "odysseus.png"
    assert hero["locked_fields"] == ["name"]
    assert witch["character"]["name"] == "Circe"
    assert story["world"]["name"] == "Eldoria"
    assert story["world"]["description"] == "Old shores"


def test_patch_unknown_thread_404(client):
    world = {"world": {"name": "Nowhere"}}
    character = {"character": {"name": "Nobody"}}
    assert client.patch("/threads/nope/world", json=world).status_code == 404
    assert client.patch("/threads/nope/characters/hero", json=character).status_code == 404


def test_patch_without_world_404(client):
    thread_id = client.post("/threads").json()["thread_id"]
    assert (
        client.patch(f"/threads/{thread_id}/world", json={"world": {"name": "X"}}).status_code
        == 404
    )
    assert (
        client.patch(
            f"/threads/{thread_id}/characters/hero", json={"character": {"name": "X"}}
        ).status_code
        == 404
    )


def test_patch_unknown_character_404(client, saved_cast):
    thread_id = _resume(client, saved_cast.story_id)
    resp = client.patch(
        f"/threads/{thread_id}/characters/missing",
        json={"character": {"name": "Nobody"}},
    )
    assert resp.status_code == 404


def test_patch_409_when_turn_in_progress(app, client, saved_cast):
    thread_id = _resume(client, saved_cast.story_id)
    lock = asyncio.Lock()
    asyncio.run(lock.acquire())
    app.state.thread_locks[thread_id] = lock
    resp = client.patch(
        f"/threads/{thread_id}/world",
        json={"world": {"name": "Blocked"}},
    )
    assert resp.status_code == 409
    assert client.get(f"/threads/{thread_id}/state").json()["story"]["world"]["name"] == "Eldoria"


@pytest.fixture
def paused_thread(client, monkeypatch):
    async def draft(self, messages):
        return AIMessage(content="A misty island.")

    monkeypatch.setattr(ChatOpenAI, "ainvoke", draft)
    thread_id = client.post("/threads").json()["thread_id"]
    client.post(f"/threads/{thread_id}/turns", json={"message": "An island"})
    assert client.get(f"/threads/{thread_id}/state").json()["awaiting_feedback"]
    return thread_id


def test_world_edit_409_during_wizard(client, paused_thread):
    thread = f"/threads/{paused_thread}"
    before = client.get(f"{thread}/state").json()
    resp = client.patch(f"{thread}/world", json={"world": {"name": "Blocked"}})
    assert resp.status_code == 409
    assert client.get(f"{thread}/state").json() == before


def test_patch_empty_body_422(client, saved_cast):
    thread_id = _resume(client, saved_cast.story_id)
    assert client.patch(f"/threads/{thread_id}/world", json={}).status_code == 422
    assert client.patch(f"/threads/{thread_id}/characters/hero", json={}).status_code == 422


@pytest.mark.parametrize("field", ["not_a_field", "image"])
def test_patch_non_lockable_field_422(client, saved_cast, field):
    thread_id = _resume(client, saved_cast.story_id)
    world = client.patch(
        f"/threads/{thread_id}/world",
        json={"world": {"name": "Eldoria"}, "world_locked_fields": [field]},
    )
    character = client.patch(
        f"/threads/{thread_id}/characters/hero",
        json={"character": {"name": "Odysseus"}, "locked_fields": [field]},
    )
    assert world.status_code == 422
    assert character.status_code == 422
    assert client.get(f"/threads/{thread_id}/state").json()["story"]["world"]["name"] == "Eldoria"


def test_patch_releases_lock(app, client, saved_cast):
    thread_id = _resume(client, saved_cast.story_id)
    resp = client.patch(
        f"/threads/{thread_id}/world",
        json={"world": {"name": "New Eldoria"}},
    )
    assert resp.status_code == 200
    assert not app.state.thread_locks[thread_id].locked()


def test_post_character_appends_and_saves(client, storyteller, saved_cast):
    thread_id = _resume(client, saved_cast.story_id)
    with _limit_checkpoint_reads(storyteller):
        resp = client.post(
            f"/threads/{thread_id}/characters",
            json={
                "character": {"name": "Penelope", "image": "other.png"},
                "locked_fields": ["name"],
            },
        )
    assert resp.status_code == 201
    assert resp.json() == client.get(f"/threads/{thread_id}/state").json()
    story = resp.json()["story"]
    hero, witch, added = story["characters"]
    assert hero["character"]["name"] == "Odysseus"
    assert witch["character"]["name"] == "Circe"
    assert added["object_id"] not in {"hero", "witch"}
    assert added["character"]["name"] == "Penelope"
    assert added["character"]["appearance"] == "Unknown"
    assert added["character"]["image"] is None
    assert added["locked_fields"] == ["name"]
    assert story["world"]["name"] == "Eldoria"
    assert story["summary"] == "A voyage"
    assert story["events"] == [StoryEvent(turn=1, event="Left Troy").model_dump()]

    saved = persistence.load_story(storyteller.saves_dir / f"{saved_cast.story_id}.json")
    assert [c["character"]["name"] for c in saved["story"]["characters"]] == [
        "Odysseus",
        "Circe",
        "Penelope",
    ]


def test_post_character_empty_body_uses_defaults(client, saved_cast):
    thread_id = _resume(client, saved_cast.story_id)
    resp = client.post(f"/threads/{thread_id}/characters", json={})
    assert resp.status_code == 201
    added = resp.json()["story"]["characters"][-1]
    assert added["object_id"] not in {"hero", "witch"}
    assert added["character"]["name"] == "Unknown"
    assert added["character"]["inventory"] == "Empty"
    assert added["locked_fields"] == []


def test_delete_character_removes_one_and_saves(client, storyteller, saved_cast):
    thread_id = _resume(client, saved_cast.story_id)
    with _limit_checkpoint_reads(storyteller):
        resp = client.delete(f"/threads/{thread_id}/characters/hero")
    assert resp.status_code == 200
    assert resp.json() == client.get(f"/threads/{thread_id}/state").json()
    story = resp.json()["story"]
    assert [c["object_id"] for c in story["characters"]] == ["witch"]
    assert story["world"]["name"] == "Eldoria"
    assert story["summary"] == "A voyage"
    assert story["events"] == [StoryEvent(turn=1, event="Left Troy").model_dump()]

    saved = persistence.load_story(storyteller.saves_dir / f"{saved_cast.story_id}.json")
    assert [c["object_id"] for c in saved["story"]["characters"]] == ["witch"]


def test_character_write_unknown_thread_404(client):
    assert client.post("/threads/nope/characters", json={}).status_code == 404
    assert client.delete("/threads/nope/characters/hero").status_code == 404


def test_character_write_without_world_404(client):
    thread_id = client.post("/threads").json()["thread_id"]
    assert client.post(f"/threads/{thread_id}/characters", json={}).status_code == 404
    assert client.delete(f"/threads/{thread_id}/characters/hero").status_code == 404


def test_delete_unknown_character_404(client, saved_cast):
    thread_id = _resume(client, saved_cast.story_id)
    resp = client.delete(f"/threads/{thread_id}/characters/missing")
    assert resp.status_code == 404
    names = [
        c["character"]["name"]
        for c in client.get(f"/threads/{thread_id}/state").json()["story"]["characters"]
    ]
    assert names == ["Odysseus", "Circe"]


def test_character_write_409_when_turn_in_progress(app, client, saved_cast):
    thread_id = _resume(client, saved_cast.story_id)
    lock = asyncio.Lock()
    asyncio.run(lock.acquire())
    app.state.thread_locks[thread_id] = lock
    assert (
        client.post(
            f"/threads/{thread_id}/characters", json={"character": {"name": "Penelope"}}
        ).status_code
        == 409
    )
    assert client.delete(f"/threads/{thread_id}/characters/hero").status_code == 409
    names = [
        c["character"]["name"]
        for c in client.get(f"/threads/{thread_id}/state").json()["story"]["characters"]
    ]
    assert names == ["Odysseus", "Circe"]


def test_character_write_409_when_awaiting_feedback(client, paused_thread):
    thread = f"/threads/{paused_thread}"
    before = client.get(f"{thread}/state").json()
    assert client.post(f"{thread}/characters", json={}).status_code == 409
    assert client.patch(f"{thread}/characters/hero", json={"character": {}}).status_code == 409
    assert client.delete(f"{thread}/characters/hero").status_code == 409
    assert client.get(f"{thread}/state").json() == before


def test_post_character_unknown_lock_field_422(client, saved_cast):
    thread_id = _resume(client, saved_cast.story_id)
    resp = client.post(
        f"/threads/{thread_id}/characters",
        json={"character": {"name": "Penelope"}, "locked_fields": ["not_a_field"]},
    )
    assert resp.status_code == 422
    names = [
        c["character"]["name"]
        for c in client.get(f"/threads/{thread_id}/state").json()["story"]["characters"]
    ]
    assert names == ["Odysseus", "Circe"]


def test_character_write_releases_lock(app, client, saved_cast):
    thread_id = _resume(client, saved_cast.story_id)
    created = client.post(f"/threads/{thread_id}/characters", json={})
    assert created.status_code == 201
    assert not app.state.thread_locks[thread_id].locked()
    deleted = client.delete(f"/threads/{thread_id}/characters/hero")
    assert deleted.status_code == 200
    assert not app.state.thread_locks[thread_id].locked()


@pytest.fixture
def provider(storyteller, monkeypatch):
    """Enable image generation with a stubbed provider that records its calls."""
    storyteller.config = storyteller.config.model_copy(
        update={"image_generation": ImageGenerationConfig(model="image-model")}
    )

    class Stub:
        calls: list[tuple[str, str]] = []
        results: list = [_image_bytes(color="green")]

    async def fake_generate(*, model, prompt, client=None):
        Stub.calls.append((model, prompt))
        result = Stub.results[min(len(Stub.calls), len(Stub.results)) - 1]
        if isinstance(result, Exception):
            raise result
        return result

    Stub.calls = []
    monkeypatch.setattr("app.image_generation.generate_image", fake_generate)
    return Stub


def test_generate_world_image_attaches_and_survives_resume(
    client, storyteller, saved_cast, provider
):
    provider.results = [_image_bytes(color="green"), _image_bytes(color="blue")]
    thread_id = _resume(client, saved_cast.story_id)
    url = f"/threads/{thread_id}/world/image"
    folder = storyteller.saves_dir / f"{saved_cast.story_id}.images"

    for color in ("green", "blue"):
        response = client.post(f"{url}/generate")
        assert response.status_code == 200
        assert "save_warning" not in response.json()
        filename = response.json()["story"]["world"]["image"]
        assert filename != "eldoria.png"
        data = _image_bytes(color=color)
        assert filename == f"{sha256(data).hexdigest()}.png"
        assert client.get(url).content == data

    assert len(list(folder.iterdir())) == 2
    model, prompt = provider.calls[0]
    assert model == "image-model"
    assert "Name: Eldoria" in prompt
    assert "Description: Old shores" in prompt
    assert "History: Unknown" not in prompt
    assert prompt.startswith("Create an illustration of this world")
    state = client.get(f"/threads/{thread_id}/state").json()["story"]
    assert [c["character"]["image"] for c in state["characters"]] == ["odysseus.png", None]

    resumed = client.post(f"/saves/{saved_cast.story_id}/resume").json()
    assert resumed["state"]["story"]["world"]["image"] == filename
    assert client.get(f"/threads/{resumed['thread_id']}/world/image").content == data


def test_generate_world_image_reports_save_warning(client, storyteller, saved_cast, provider):
    thread_id = _resume(client, saved_cast.story_id)
    storyteller._auto_save = lambda *args, **kwargs: "Autosave failed"
    response = client.post(f"/threads/{thread_id}/world/image/generate")
    assert response.status_code == 200
    assert response.json()["save_warning"] == "Autosave failed"


@pytest.mark.parametrize("description", ["Unknown", "  ", ""])
def test_generate_world_image_requires_description(client, storyteller, provider, description):
    story = Story(title="Beta", world=World(name="Eldoria", description=description))
    messages = [HumanMessage(content="hi"), AIMessage(content="Welcome.")]
    persistence.save_story(story, messages, "story", "old-thread", storyteller.saves_dir)
    thread_id = _resume(client, story.story_id)
    response = client.post(f"/threads/{thread_id}/world/image/generate")
    assert response.status_code == 422
    assert provider.calls == []


def test_generate_world_image_prerequisites_skip_provider(
    app, client, storyteller, saved_cast, provider
):
    thread_id = _resume(client, saved_cast.story_id)
    url = f"/threads/{thread_id}/world/image/generate"
    assert client.post("/threads/missing/world/image/generate").status_code == 404
    empty_thread = client.post("/threads").json()["thread_id"]
    assert client.post(f"/threads/{empty_thread}/world/image/generate").status_code == 404

    lock = asyncio.Lock()
    asyncio.run(lock.acquire())
    app.state.thread_locks[thread_id] = lock
    assert client.post(url).status_code == 409
    lock.release()

    storyteller.saves_dir = None
    assert client.post(url).status_code == 409
    storyteller.saves_dir = Path(storyteller.config.saves_dir)
    storyteller.config = storyteller.config.model_copy(update={"image_generation": None})
    assert client.post(url).status_code == 409
    assert provider.calls == []


@pytest.mark.parametrize(
    ("result", "status"),
    [
        (ImageProviderError("boom"), 502),
        (ImageTimeoutError("slow"), 504),
        (InvalidImageResult("bad"), 502),
        (b"not an image", 502),
    ],
    ids=["provider", "timeout", "invalid-result", "invalid-image"],
)
def test_generate_world_image_failure_preserves_attachment(
    app, client, storyteller, saved_cast, provider, result, status
):
    provider.results = [result]
    thread_id = _resume(client, saved_cast.story_id)
    response = client.post(f"/threads/{thread_id}/world/image/generate")
    assert response.status_code == status
    state = client.get(f"/threads/{thread_id}/state").json()["story"]
    assert state["world"]["image"] == "eldoria.png"
    assert not app.state.thread_locks[thread_id].locked()
    assert not (storyteller.saves_dir / f"{saved_cast.story_id}.images").exists()


def test_generate_world_image_storage_failure_preserves_attachment(
    app, client, saved_cast, provider, monkeypatch
):
    def fail(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr("app.images.save_image", fail)
    thread_id = _resume(client, saved_cast.story_id)
    response = client.post(f"/threads/{thread_id}/world/image/generate")
    assert response.status_code == 500
    state = client.get(f"/threads/{thread_id}/state").json()["story"]
    assert state["world"]["image"] == "eldoria.png"
    assert not app.state.thread_locks[thread_id].locked()


@pytest.fixture
def appearance_cast(storyteller):
    story = Story(
        title="Gamma",
        world=World(name="Eldoria", description="Old shores"),
        characters=[
            CharacterObject(
                object_id="hero",
                character=Character(name="Odysseus", appearance="Weathered sailor", image="a.png"),
                locked_fields=["name"],
            ),
            CharacterObject(
                object_id="witch",
                character=Character(name="Circe", appearance="Tall, green-eyed", goals="Rule"),
            ),
            CharacterObject(object_id="ghost", character=Character(name="Shade")),
        ],
    )
    messages = [HumanMessage(content="hi"), AIMessage(content="Welcome.")]
    persistence.save_story(story, messages, "story", "old-thread", storyteller.saves_dir)
    return story


def test_generate_character_image_targets_one_character(
    client, storyteller, appearance_cast, provider
):
    thread_id = _resume(client, appearance_cast.story_id)
    before = client.get(f"/threads/{thread_id}/state").json()["story"]
    url = f"/threads/{thread_id}/characters/witch/image"

    response = client.post(f"{url}/generate")

    assert response.status_code == 200
    story = response.json()["story"]
    data = _image_bytes(color="green")
    assert story["characters"][1]["character"]["image"] == f"{sha256(data).hexdigest()}.png"
    story["characters"][1]["character"]["image"] = None
    assert story == before
    assert client.get(url).content == data
    assert client.get(f"/threads/{thread_id}/characters/hero/image").status_code == 404
    model, prompt = provider.calls[0]
    assert model == "image-model"
    assert prompt.startswith("Create a portrait of this character")
    assert "Name: Circe\nAppearance: Tall, green-eyed\nGoals: Rule" in prompt
    assert "Odysseus" not in prompt

    resumed = client.post(f"/saves/{appearance_cast.story_id}/resume").json()
    assert client.get(f"/threads/{resumed['thread_id']}/characters/witch/image").content == data


def test_generate_character_image_errors_skip_provider(
    app, client, storyteller, appearance_cast, provider
):
    thread_id = _resume(client, appearance_cast.story_id)
    base = f"/threads/{thread_id}/characters"
    assert client.post(f"{base}/missing/image/generate").status_code == 404
    assert client.post("/threads/missing/characters/hero/image/generate").status_code == 404
    assert client.post(f"{base}/ghost/image/generate").status_code == 422
    lock = asyncio.Lock()
    asyncio.run(lock.acquire())
    app.state.thread_locks[thread_id] = lock
    assert client.post(f"{base}/hero/image/generate").status_code == 409
    lock.release()
    assert provider.calls == []


def test_generate_character_image_failure_preserves_attachment(
    app, client, appearance_cast, provider
):
    provider.results = [ImageProviderError("boom")]
    thread_id = _resume(client, appearance_cast.story_id)
    response = client.post(f"/threads/{thread_id}/characters/hero/image/generate")
    assert response.status_code == 502
    story = client.get(f"/threads/{thread_id}/state").json()["story"]
    assert story["characters"][0]["character"]["image"] == "a.png"
    assert not app.state.thread_locks[thread_id].locked()


@pytest.mark.parametrize("target", ["world", "characters/hero"])
@pytest.mark.parametrize(
    "body",
    [
        pytest.param(b'{"created": 1, "data": [{"b64_json": 123}]}', id="numeric-payload"),
        pytest.param(b'{"data": [', id="invalid-json"),
    ],
)
def test_malformed_image_provider_response_preserves_attachment(
    app, client, storyteller, appearance_cast, monkeypatch, target, body
):
    storyteller.config = storyteller.config.model_copy(
        update={"image_generation": ImageGenerationConfig(model="image-model")}
    )
    transport = httpx.MockTransport(
        lambda request: httpx.Response(
            200, content=body, headers={"Content-Type": "application/json"}
        )
    )

    def fake_client(**kwargs):
        return AsyncOpenAI(http_client=httpx.AsyncClient(transport=transport), **kwargs)

    monkeypatch.setattr("app.image_generation.AsyncOpenAI", fake_client)
    thread_id = _resume(client, appearance_cast.story_id)
    url = f"/threads/{thread_id}/{target}/image"
    original = _image_bytes()
    attached = client.put(url, files={"file": ("previous.png", original, "image/png")})
    assert attached.status_code == 200

    response = client.post(f"{url}/generate")

    assert response.status_code == 502
    assert client.get(f"/threads/{thread_id}/state").json()["story"] == attached.json()["story"]
    assert client.get(url).content == original
    assert not app.state.thread_locks[thread_id].locked()


def test_image_prompt_endpoints_return_composed_default(client, appearance_cast, provider):
    thread_id = _resume(client, appearance_cast.story_id)
    world = client.get(f"/threads/{thread_id}/world/image/prompt")
    assert world.status_code == 200
    assert "Name: Eldoria" in world.json()["prompt"]
    character = client.get(f"/threads/{thread_id}/characters/hero/image/prompt")
    assert character.status_code == 200
    assert "Weathered sailor" in character.json()["prompt"]
    assert client.get(f"/threads/{thread_id}/characters/nope/image/prompt").status_code == 404
    assert client.get(f"/threads/{thread_id}/characters/ghost/image/prompt").status_code == 422
    assert provider.calls == []


def test_generate_image_uses_prompt_override_once(client, appearance_cast, provider):
    thread_id = _resume(client, appearance_cast.story_id)
    world_url = f"/threads/{thread_id}/world/image/generate"
    response = client.post(world_url, json={"prompt": "A misty harbor at dawn"})
    assert response.status_code == 200
    assert provider.calls[-1] == ("image-model", "A misty harbor at dawn")

    response = client.post(
        f"/threads/{thread_id}/characters/ghost/image/generate", json={"prompt": "Custom"}
    )
    assert response.status_code == 200
    assert provider.calls[-1] == ("image-model", "Custom")

    assert client.post(world_url).status_code == 200  # no body: composed default again
    assert provider.calls[-1][1].startswith("Create an illustration of this world")
    assert client.post(world_url, json={}).status_code == 200


def test_image_writes_reuse_the_committed_state(client, storyteller, saved_cast, provider):
    thread_id = _resume(client, saved_cast.story_id)
    url = f"/threads/{thread_id}/world/image"
    writes = [
        lambda: client.put(url, files={"file": ("w.png", _image_bytes(), "image/png")}),
        lambda: client.post(f"{url}/generate"),
        lambda: client.delete(url),
    ]

    for write in writes:
        with _limit_checkpoint_reads(storyteller):
            response = write()
        assert response.status_code == 200
        assert response.json() == client.get(f"/threads/{thread_id}/state").json()


@pytest.mark.parametrize("prompt", ["", "   "])
def test_generate_image_blank_prompt_override_skips_provider(client, saved_cast, provider, prompt):
    thread_id = _resume(client, saved_cast.story_id)
    response = client.post(f"/threads/{thread_id}/world/image/generate", json={"prompt": prompt})
    assert response.status_code == 422
    assert provider.calls == []
