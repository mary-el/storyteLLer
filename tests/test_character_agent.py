import asyncio

from langchain_openai import ChatOpenAI

from app.agents.character_agent import CharacterAgent
from app.config.schema import AppConfig
from app.state.schemas import Character, CharacterObject, Story


def _make_agent() -> CharacterAgent:
    app_config = AppConfig.model_validate(
        {
            "story_narrator": {"system_prompt": "narrate"},
            "story_update": {"archive_prompt": "archive"},
            "agents": {
                "character": {"instructions": "Maintain characters.\n{instruction}"},
                "world": {"generation_instructions": "gen", "extraction_instructions": "ext"},
            },
        }
    )
    llm = ChatOpenAI(model="gpt-4o-mini", api_key="test-key")
    return CharacterAgent(llm, app_config=app_config)


def _story_with(name: str) -> Story:
    return Story(characters=[CharacterObject(character=Character(name=name))])


class _QueuedExtractor:
    """Stands in for trustcall's extractor: one canned (responses, metadata) result per call,
    in order. Records the `existing` list it was given on each call for assertions."""

    def __init__(self, results):
        self._results = list(results)
        self.calls: list[dict] = []

    async def ainvoke(self, payload):
        self.calls.append(payload)
        responses, response_metadata = self._results.pop(0)
        return {"responses": responses, "response_metadata": response_metadata}


class _FailingExtractor:
    async def ainvoke(self, payload):
        raise RuntimeError("boom")


class _EmptyExtractor:
    """Simulates trustcall silently dropping a tool call (e.g. an unresolved PatchDoc
    target) — returns a well-formed result with zero responses, no exception raised."""

    def __init__(self):
        self.calls = 0

    async def ainvoke(self, payload):
        self.calls += 1
        return {"responses": [], "response_metadata": []}


def _run(coro):
    return asyncio.run(coro)


class TestCharacterAgentRun:
    def test_update_patches_existing_character_by_id(self):
        agent = _make_agent()
        story = Story(
            characters=[CharacterObject(character=Character(name="Odysseus", image="odysseus.png"))]
        )
        existing_id = story.characters[0].object_id
        patched = Character(name="Odysseus", inventory="A bow")
        agent.extractor = _QueuedExtractor(
            [([patched], [{"id": "call1", "json_doc_id": existing_id}])]
        )

        result = _run(
            agent.run(
                {"story": story, "_pending_character_commands": ["Odysseus just picked up a bow"]}
            )
        )

        updated_story = result["story"]
        assert len(updated_story.characters) == 1
        assert updated_story.characters[0].object_id == existing_id
        assert updated_story.characters[0].character.inventory == "A bow"
        assert updated_story.characters[0].character.image == "odysseus.png"
        assert "image" not in agent.extractor.calls[0]["existing"][0][2]

    def test_update_keeps_locked_fields(self):
        agent = _make_agent()
        story = Story(
            characters=[
                CharacterObject(
                    character=Character(name="Odysseus", backstory="King of Ithaca"),
                    locked_fields=["name", "backstory"],
                )
            ]
        )
        existing_id = story.characters[0].object_id
        patched = Character(name="Nobody", backstory="A beggar", inventory="A bow")
        agent.extractor = _QueuedExtractor(
            [([patched], [{"id": "call1", "json_doc_id": existing_id}])]
        )

        result = _run(
            agent.run(
                {"story": story, "_pending_character_commands": ["Odysseus disguises himself"]}
            )
        )

        updated = result["story"].characters[0]
        assert updated.character.name == "Odysseus"
        assert updated.character.backstory == "King of Ithaca"
        assert updated.character.inventory == "A bow"
        assert updated.locked_fields == ["name", "backstory"]

    def test_create_appends_new_character_without_json_doc_id(self):
        agent = _make_agent()
        story = _story_with("Odysseus")
        new_char = Character(name="Calypso")
        agent.extractor = _QueuedExtractor([([new_char], [{"id": "call1"}])])

        result = _run(
            agent.run(
                {
                    "story": story,
                    "_pending_character_commands": ["Introduce a nymph named Calypso"],
                }
            )
        )

        updated_story = result["story"]
        assert len(updated_story.characters) == 2
        names = {c.character.name for c in updated_story.characters}
        assert names == {"Odysseus", "Calypso"}

    def test_each_command_gets_its_own_call_even_when_batched(self):
        """Regression test: previously all commands for a turn were sent in ONE trustcall
        call, and tool_choice="any" only guarantees *some* tool call is made — not one per
        command — so the model could silently fulfill only some of several pending commands
        (e.g. patch an existing character but skip introducing a new one). Each command must
        now get its own extractor call, guaranteeing every command is actually resolved."""
        agent = _make_agent()
        story = _story_with("Penelope")
        existing_id = story.characters[0].object_id
        patched = Character(name="Penelope", state="Waiting anxiously")
        created = Character(name="Telemachus")
        agent.extractor = _QueuedExtractor(
            [
                ([patched], [{"id": "call1", "json_doc_id": existing_id}]),
                ([created], [{"id": "call2"}]),
            ]
        )

        result = _run(
            agent.run(
                {
                    "story": story,
                    "_pending_character_commands": [
                        "Penelope is anxiously waiting",
                        "Telemachus enters the room",
                    ],
                }
            )
        )

        assert len(agent.extractor.calls) == 2
        updated_story = result["story"]
        assert len(updated_story.characters) == 2
        names = {c.character.name for c in updated_story.characters}
        assert names == {"Penelope", "Telemachus"}

    def test_later_command_sees_character_created_by_earlier_command(self):
        agent = _make_agent()
        story = Story(characters=[])
        created = Character(name="Timon")
        patched = Character(name="Timon", inventory="A lantern")
        agent.extractor = _QueuedExtractor(
            [
                ([created], [{"id": "call1"}]),
                ([patched], [{"id": "call2", "json_doc_id": None}]),
            ]
        )

        _run(
            agent.run(
                {
                    "story": story,
                    "_pending_character_commands": [
                        "Introduce a stable boy named Timon",
                        "Timon just picked up a lantern",
                    ],
                }
            )
        )

        second_call_existing = agent.extractor.calls[1]["existing"]
        assert len(second_call_existing) == 1
        assert second_call_existing[0][2]["name"] == "Timon"

    def test_partial_failure_still_applies_successful_commands(self):
        agent = _make_agent()
        story = _story_with("Odysseus")
        existing_id = story.characters[0].object_id
        patched = Character(name="Odysseus", inventory="A bow")

        class _MixedExtractor:
            def __init__(self):
                self.calls = 0

            async def ainvoke(self, payload):
                self.calls += 1
                if self.calls == 1:
                    raise RuntimeError("boom")
                return {
                    "responses": [patched],
                    "response_metadata": [{"id": "call2", "json_doc_id": existing_id}],
                }

        agent.extractor = _MixedExtractor()

        result = _run(
            agent.run(
                {
                    "story": story,
                    "_pending_character_commands": [
                        "This command will fail",
                        "Odysseus just picked up a bow",
                    ],
                }
            )
        )

        updated_story = result["story"]
        assert updated_story.characters[0].character.inventory == "A bow"

    def test_unresolved_patch_target_falls_back_to_insert_only(self):
        """Regression test: if the model's PatchDoc targets an id trustcall can't find in
        `existing` (hallucinated/stale id), trustcall silently drops the tool call with no
        retry and no error — result["responses"] comes back empty. Previously this meant the
        character command just vanished with no character created at all. The agent must now
        fall back to an insert-only extractor so the character still appears."""
        agent = _make_agent()
        story = _story_with("Odysseus")
        agent.extractor = _EmptyExtractor()
        created = Character(name="Calypso")
        agent.insert_only_extractor = _QueuedExtractor([([created], [{"id": "call1"}])])

        result = _run(
            agent.run(
                {
                    "story": story,
                    "_pending_character_commands": ["Introduce a nymph named Calypso"],
                }
            )
        )

        assert agent.extractor.calls == 1
        updated_story = result["story"]
        assert len(updated_story.characters) == 2
        names = {c.character.name for c in updated_story.characters}
        assert names == {"Odysseus", "Calypso"}

    def test_both_extractors_empty_skips_command(self):
        agent = _make_agent()
        story = _story_with("Odysseus")
        agent.extractor = _EmptyExtractor()
        agent.insert_only_extractor = _EmptyExtractor()

        result = _run(
            agent.run(
                {"story": story, "_pending_character_commands": ["Introduce a nymph named Calypso"]}
            )
        )

        assert result == {}

    def test_no_commands_returns_empty_dict(self):
        agent = _make_agent()
        story = _story_with("Odysseus")
        result = _run(agent.run({"story": story, "_pending_character_commands": []}))
        assert result == {}

    def test_no_story_returns_empty_dict(self):
        agent = _make_agent()
        result = _run(
            agent.run({"story": None, "_pending_character_commands": ["Introduce Timon"]})
        )
        assert result == {}

    def test_unknown_json_doc_id_inserts_new_character(self):
        """Regression test: a truthy json_doc_id that matches no existing character
        (hallucinated/stale id from the model) must not crash or drop the character —
        it falls through to insert so the character data is still applied."""
        agent = _make_agent()
        story = _story_with("Odysseus")
        patched = Character(name="Odysseus", inventory="A bow")
        agent.extractor = _QueuedExtractor(
            [([patched], [{"id": "call1", "json_doc_id": "bogus-id"}])]
        )

        result = _run(
            agent.run(
                {"story": story, "_pending_character_commands": ["Odysseus just picked up a bow"]}
            )
        )

        updated_story = result["story"]
        assert len(updated_story.characters) == 2
        assert updated_story.characters[-1].character.inventory == "A bow"

    def test_extractor_failure_returns_empty_dict(self):
        agent = _make_agent()
        story = _story_with("Odysseus")
        agent.extractor = _FailingExtractor()

        result = _run(
            agent.run({"story": story, "_pending_character_commands": ["Introduce Timon"]})
        )
        assert result == {}
