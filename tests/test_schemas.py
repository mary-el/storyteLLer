import pytest

from app.state.schemas import (
    Character,
    CharacterObject,
    Story,
    TurnSummary,
    World,
    apply_locks,
    coerce_story,
)


class TestCoerceStory:
    def test_none_passthrough(self):
        assert coerce_story(None) is None

    def test_story_instance_passthrough(self):
        story = Story(title="X")
        assert coerce_story(story) is story

    def test_dict_is_validated(self):
        story = coerce_story({"title": "From dict", "summary": "s"})
        assert isinstance(story, Story)
        assert story.title == "From dict"

    def test_unsupported_type_returns_none(self):
        assert coerce_story("not a story") is None


class TestModels:
    def test_character_defaults(self):
        char = Character()
        assert char.name == "Unknown"
        assert char.inventory == "Empty"

    def test_story_json_round_trip(self):
        story = Story(title="Round trip", world=World(name="W"))
        restored = Story.model_validate(story.model_dump(mode="json"))
        assert restored == story
        assert restored.story_id == story.story_id

    def test_old_save_without_turn_summaries_validates(self):
        story = Story.model_validate({"title": "Old", "summary": "A voyage"})
        assert story.summary == "A voyage"
        assert story.turn_summaries == []

    def test_turn_summaries_round_trip(self):
        story = Story(
            title="Voyage",
            summary="The fog lifts.",
            turn_summaries=[
                TurnSummary(
                    turn=1,
                    summary="The fog lifts.",
                    title="Fog",
                    user_message_id="msg-1",
                )
            ],
        )
        restored = Story.model_validate(story.model_dump(mode="json"))
        assert restored.turn_summaries == story.turn_summaries
        assert restored.summary == "The fog lifts."

    def test_old_save_without_locks_validates(self):
        story = Story.model_validate(
            {"title": "Old", "world": {"name": "W"}, "characters": [{"character": {"name": "A"}}]}
        )
        assert story.world_locked_fields == []
        assert story.characters[0].locked_fields == []

    def test_old_save_without_images_defaults_to_none(self):
        story = Story.model_validate({"world": {}, "characters": [{"character": {}}]})
        assert story.world.image is None
        assert story.characters[0].character.image is None

    @pytest.mark.parametrize("model", [World, Character])
    def test_image_is_omitted_from_tool_schema(self, model):
        assert "image" not in model.model_json_schema()["properties"]

    def test_locks_round_trip(self):
        story = Story(
            world=World(name="W"),
            world_locked_fields=["name"],
            characters=[
                CharacterObject(character=Character(name="A"), locked_fields=["backstory"])
            ],
        )
        restored = Story.model_validate(story.model_dump(mode="json"))
        assert restored.world_locked_fields == ["name"]
        assert restored.characters[0].locked_fields == ["backstory"]


def test_update_world_preserves_attachments_unless_explicitly_replaced():
    story = Story(world=World(name="Before", image="old.png"), world_locked_fields=["history"])
    draft = World(name="After", image="new.png")
    locks = ["name"]
    edited = story.update_world(draft, locks)
    locks.clear()

    assert edited.world == World(name="After", image="old.png")
    assert edited.world_locked_fields == ["name"]
    assert story.world.name == "Before"
    assert story.world_locked_fields == ["history"]
    assert story.update_world(draft, replace_image=True).world.image == "new.png"
    assert story.update_world(World(), replace_image=True).world.image is None


@pytest.mark.parametrize("field", ["image", "missing"])
def test_update_world_rejects_non_text_locks(field):
    with pytest.raises(ValueError, match="Unknown lock fields"):
        Story(world=World()).update_world(World(), [field])


class TestCharacterCast:
    def test_add_character_appends_defaults(self):
        story = Story(characters=[CharacterObject(object_id="hero", character=Character(name="A"))])
        updated = story.add_character()

        assert updated is not story
        assert [c.object_id for c in story.characters] == ["hero"]
        assert [c.character.name for c in updated.characters] == ["A", "Unknown"]
        assert updated.characters[-1].character.inventory == "Empty"
        assert updated.characters[-1].locked_fields == []
        assert updated.characters[-1].object_id != "hero"

    def test_add_character_appends_supplied_character_and_locks(self):
        story = Story(title="Voyage", summary="A voyage")
        updated = story.add_character(Character(name="Circe"), ["name"])

        added = updated.characters[-1]
        assert added.character.name == "Circe"
        assert added.character.appearance == "Unknown"
        assert added.locked_fields == ["name"]
        assert updated.title == "Voyage"
        assert updated.summary == "A voyage"
        assert story.characters == []

    def test_add_character_assigns_a_new_id(self):
        story = Story()
        first = story.add_character()
        second = first.add_character()

        ids = [c.object_id for c in second.characters]
        assert len(ids) == 2
        assert len(set(ids)) == 2

    def test_remove_character_keeps_the_rest_in_order(self):
        story = Story(
            characters=[
                CharacterObject(object_id="hero", character=Character(name="A")),
                CharacterObject(object_id="witch", character=Character(name="B")),
                CharacterObject(object_id="crew", character=Character(name="C")),
            ]
        )
        updated = story.remove_character("witch")

        assert [c.object_id for c in updated.characters] == ["hero", "crew"]
        assert [c.object_id for c in story.characters] == ["hero", "witch", "crew"]

    def test_remove_character_allows_an_empty_cast(self):
        story = Story(characters=[CharacterObject(object_id="hero")])
        updated = story.remove_character("hero")
        assert updated.characters == []

    def test_remove_missing_character_raises(self):
        story = Story(characters=[CharacterObject(object_id="hero")])
        with pytest.raises(KeyError, match="missing"):
            story.remove_character("missing")
        assert story.characters[0].object_id == "hero"

    def test_update_character_replaces_one_and_keeps_order(self):
        story = Story(
            title="Voyage",
            summary="A voyage",
            characters=[
                CharacterObject(object_id="hero", character=Character(name="A")),
                CharacterObject(
                    object_id="witch",
                    character=Character(name="B", appearance="Tall"),
                    locked_fields=["appearance"],
                ),
            ],
        )
        locks = ["name"]
        updated = story.update_character("hero", Character(name="Ulysses"), locks)
        locks.append("backstory")

        hero, witch = updated.characters
        assert hero.object_id == "hero"
        assert hero.character.name == "Ulysses"
        assert hero.character.appearance == "Unknown"
        assert hero.locked_fields == ["name"]
        assert witch.character.name == "B"
        assert witch.locked_fields == ["appearance"]
        assert updated.title == "Voyage"
        assert updated.summary == "A voyage"
        assert story.characters[0].character.name == "A"

    def test_update_missing_character_raises(self):
        story = Story(characters=[CharacterObject(object_id="hero", character=Character(name="A"))])
        with pytest.raises(KeyError, match="missing"):
            story.update_character("missing", Character(name="Nobody"), [])
        assert story.characters[0].character.name == "A"


class TestApplyLocks:
    def test_locked_fields_keep_old_values(self):
        old = Character(name="Aria", backstory="Orphan", inventory="Sword")
        new = Character(name="Aria", backstory="Princess", inventory="Shield")
        result = apply_locks(old, new, ["backstory"])
        assert result.backstory == "Orphan"
        assert result.inventory == "Shield"

    def test_no_locks_returns_new(self):
        new = Character(name="B")
        assert apply_locks(Character(name="A"), new, []) is new

    def test_unknown_field_ignored(self):
        new = World(name="New")
        assert apply_locks(World(name="Old"), new, ["missing"]).name == "New"


def test_world_image_description_lists_every_known_field():
    world = World(
        name="Eldoria",
        description="Old shores",
        history="Founded by exiles",
        culture="Seafaring",
        image="eldoria.png",
    )
    assert world.image_description() == (
        "Name: Eldoria\n"
        "Description: Old shores\n"
        "History: Founded by exiles\n"
        "Culture: Seafaring"
    )


@pytest.mark.parametrize(
    ("name", "description", "expected"),
    [
        ("Unknown", " Old shores ", "Description: Old shores"),
        ("Eldoria", "Unknown", None),
        ("Eldoria", "  ", None),
    ],
)
def test_world_image_description_requires_description(name, description, expected):
    assert World(name=name, description=description).image_description() == expected


def test_character_image_description_lists_known_fields():
    character = Character(name="Circe", appearance="Tall", goals="Rule", image="c.png")
    assert character.image_description() == (
        "Name: Circe\nAppearance: Tall\nGoals: Rule\nInventory: Empty"
    )
    assert Character(name="Circe", appearance="Unknown").image_description() is None
