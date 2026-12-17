# StoryteLLer

![CI](https://github.com/mary-el/storyteLLer/actions/workflows/ci.yml/badge.svg)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

![](media/storyteller_img.png)

Lightweight LangGraph-based storytelling assistant: build a **world**, then run the **story** with rolling memory. Characters are created and updated on the fly, the moment they're mentioned.

## Highlights

- **Multi-agent LangGraph architecture** — a top-level graph with a story narrator, character agent, and `story_update` archivist, driven by structured JSON routing decisions.
- **Human-in-the-loop world generation** — the world wizard iterates on user feedback and extracts a structured `World` via [trustcall](https://github.com/hinthornw/trustcall) JSON-patching.
- **On-demand character agent** — characters are created and patched in the background (trustcall extraction, no interactive wizard) whenever the narrator mentions a new or changed character; the model itself resolves which character each mention refers to, using the full character list.
- **Rolling story memory** — a `Story` aggregate in graph state (world, characters, rolling summary, events, and one summary snapshot per story turn) that the narrator sees each turn and that is saved to disk.
- **Rewrite a message** — edit an earlier user line and continue from there. That line and everything after it are dropped, including later events; the world and characters stay.
- **Dual interfaces** — an interactive CLI and a Streamlit app (chat plus a world/character editor), both with auto-save/load persistence.
- **Provider-agnostic LLM setup** — works with any OpenAI-compatible endpoint (Groq, OpenAI, local servers) via a single YAML config.

## Setup

Requires Python 3.12+. With [uv](https://docs.astral.sh/uv/) (recommended):

```bash
uv sync
```

Or with pip:

```bash
pip install -e .
```

Copy [`.env.example`](.env.example) to `.env` and add your API key:

```env
OPENAI_API_KEY=your_key_here
```

The default provider and model come from `llm.base_url` and `llm.model` in [`app/config/default.yaml`](app/config/default.yaml). To use another OpenAI-compatible provider, set those fields and use its key for `OPENAI_API_KEY`. Set `APP_CONFIG_PATH` to load your own YAML configuration.

### Image generation settings

The optional `image_generation` section configures the model and prompts for the planned world and character image actions.

```yaml
image_generation:
  model: gpt-image-2.5-sunburst
  world_prompt: "Create an illustration of this world by description: {world}"
  character_prompt: "Create a portrait of this character by description: {character}"
```

Set `model` to an image generation model and customize either prompt independently. The prompts shown above are the defaults. The model and prompts must contain non-whitespace text. Each prompt may be literal text or use its own bare placeholder (`{world}` or `{character}`) to include the saved subject description. Double literal braces as `{{` and `}}`. Unsupported placeholders and malformed braces fail configuration validation. Omit `image_generation` to leave generation disabled.

## Run

**CLI**

```bash
python -m app.main
python -m app.main --user-id user123
```

Type `/load` to pick a saved world and resume. Type `exit` or `quit` to finish. When the world wizard asks for feedback, type `done` to approve the current draft or retry world creation. During the story, `done` exits.

If narration fails, resend your last line, including `done` if you just approved the world.

**Streamlit UI**

```bash
streamlit run app/ui.py
```

Two pages, sharing the current story:

- **Chat** — play the story. The sidebar shows phase, world, characters, rolling summary, and events. Saved world and character images appear above their details.
- **World & Characters** — edit the current story's world and each character. Lock a field to keep the narrator from overwriting it; you can still change it here. Add a character or delete one from the same page.

Chat actions:

- **New Story** — start a fresh session on a new thread (old saves stay on disk).
- **Load a world** — resume a saved story; chat history is restored from the save file.
- **Rewrite** (✍) — copies that line into the composer. Sending asks you to confirm: this message and everything after it will be removed, including later events; the world and characters stay. Confirm rewinds to that line and narrates the edited text. Cancel restores the normal chat box.
- **Retry** — resends the submitted text after a narration error.

World creation starts automatically on first load (same bootstrap as the CLI). Saving an edit on **World & Characters** updates live graph state and the save file, so the next turn uses the change.

Choose a PNG, JPEG, or WebP file in the world or character form to add or replace its image. Click **Clear image** to stage removal or **Undo clear** to keep the attachment. **Save world** or **Save character** applies the image change along with your text and lock edits. Clearing keeps the file on disk.

Click **Generate image** to create an illustration from the last saved description (the world `description` or a character `appearance`); unsaved text in the form is not used. The button needs `image_generation` configured and a save directory, and it is disabled while the world wizard is paused. Resolve a staged upload or clear before generating. A generation error keeps the current attachment and your draft edits. Open **Generation prompt** under the buttons to see the full prompt that will be sent. Edit it to change the next generation only (it is not saved with the story), or press **Reset prompt** to go back to the default built from the saved description. A blank prompt is rejected. Click an image to download it.

Open the editor with **Edit world & characters** in Chat. **Back to Chat** asks for confirmation if any world or character has unsaved text, lock, or image edits. Choose **Keep editing** to keep your drafts or **Discard and leave** to return to Chat and discard them. A generation prompt override applies to image generation only. Reloading or closing the browser tab can discard drafts.

**HTTP API**

```bash
uv run uvicorn app.api:app --reload
```

A FastAPI wrapper around `Storyteller.init` / `tell` / `load` / `update_story`. Interactive docs are at `http://localhost:8000/docs`. An optional `X-User-Id` header selects the user (default `1`). CORS origins come from `STORYTELLER_CORS_ORIGINS` (comma-separated, default `http://localhost:5173`).

| Method | Path | Purpose |
| --- | --- | --- |
| `POST` | `/threads` | Start a thread; returns `thread_id` and the greeting |
| `POST` | `/threads/{thread_id}/turns` | Send `{"message": "..."}`; streams the turn over SSE |
| `GET` | `/threads/{thread_id}/state` | Phase, turn, story, pending prompt, chat history (each message includes `id`) |
| `POST` | `/threads/{thread_id}/rewind` | Drop a user message and everything after it; body `{"user_message_id": "..."}`; returns the truncated thread state and does not narrate |
| `PATCH` | `/threads/{thread_id}/world` | Replace the world and its locked fields |
| `PUT`, `GET`, `DELETE` | `/threads/{thread_id}/world/image` | Upload, fetch, or clear the world image |
| `POST` | `/threads/{thread_id}/world/image/generate` | Generate and attach a world image from the saved description, or from an optional `{"prompt": "..."}` body |
| `GET` | `/threads/{thread_id}/world/image/prompt` | The default prompt generation would use for the saved world |
| `POST` | `/threads/{thread_id}/characters` | Append a character; the server assigns `object_id` |
| `PATCH` | `/threads/{thread_id}/characters/{object_id}` | Replace one character and its locked fields |
| `PUT`, `GET`, `DELETE` | `/threads/{thread_id}/characters/{object_id}/image` | Upload, fetch, or clear a character image |
| `POST` | `/threads/{thread_id}/characters/{object_id}/image/generate` | Generate and attach a character portrait from the saved appearance, or from an optional `{"prompt": "..."}` body |
| `GET` | `/threads/{thread_id}/characters/{object_id}/image/prompt` | The default prompt generation would use for the saved character |
| `DELETE` | `/threads/{thread_id}/characters/{object_id}` | Remove one character |
| `GET` | `/saves` | List saved stories, newest first |
| `POST` | `/saves/{story_id}/resume` | Load a save into a new thread |

A turn streams `node` events as graph steps finish, then one `message` event (`text`, `awaiting_feedback`) or an `error`, then `done`. Sending a second turn to a thread while one is running returns `409`.

After a narration error, send the same message again to retry. The failed submission is removed from the transcript. An approved world stays in the thread if the opening narration fails.

If autosave fails, the turn's `message` event or the edit or rewind response includes a `save_warning`. The updated story is usable in memory and the next successful save writes the current state.

Rewind uses the `id` from thread state. An unknown id, or an id that is not a user message, returns `404`. A rewind while a turn is running returns `409`. After rewind, send the edited text with the turns route.

Thread state includes the active wizard transcript while world setup is paused. Rewinding wizard feedback keeps the earlier draft and lets the next submitted message continue the wizard.

World and character patches replace the editable text fields (omitted fields use schema defaults) and write the save file. The optional `image` filename in story state is preserved by text edits.

Image uploads take a single multipart `file` and return the updated thread state. They accept still PNG, JPEG, and WebP files up to 10 MiB and 20 megapixels. Files go in `<saves_dir>/<story_id>.images/` under content-based filenames, and replacing an attachment keeps the previous file. Copy the image folder with the JSON file when moving a story.

`POST /threads/{thread_id}/world/image/generate` takes an optional body `{"prompt": "..."}`. Without it, it builds the `world_prompt` from every saved world text field (`name`, `description`, `history`, and so on, skipping blank or `Unknown` ones; the description must be set), asks the image model for one image, and attaches it like an upload. It needs `image_generation` configured and a save directory, with `OPENAI_API_KEY` in the environment. It returns the updated thread state, including any `save_warning`, and keeps the previous file when regenerating. A supplied `prompt` replaces the composed prompt for that request only; it is sent as written, is not stored, and a blank one returns `422` without calling the provider. Fetch the composed default with the matching `GET .../image/prompt` route to prefill an editor. Errors leave the current attachment unchanged and release the thread lock:

`POST /threads/{thread_id}/characters/{object_id}/image/generate` works the same way for one character. It uses `character_prompt` with that character's saved text fields, requires an `appearance`, and changes only that character's image. Unknown characters return `404` and a blank or `Unknown` appearance returns `422`; both skip the provider.

| Status | Cause |
| --- | --- |
| `404` | Thread, world, or character not found |
| `409` | Another write or turn is in progress, a chat step is pending, generation is not configured, or there is no save directory |
| `422` | The world description is blank or `Unknown` |
| `502` | The image provider failed or returned an invalid image |
| `504` | The provider did not respond within 180 seconds |
| `500` | The image file could not be written |

Fetching an image returns its bytes with the matching image media type, or `404` if the attachment is unavailable. Clearing an image sets the reference to `null`, keeps the file on disk, and returns the updated thread state. Repeated clears succeed.

Creating a character appends one with a server-assigned id. An empty body uses schema defaults. Deleting a character removes that id and keeps the rest of the cast in order. These edits return `409` while a turn is running or the world wizard is waiting for feedback, `404` when the thread has no world yet (or the character id is unknown), and `422` for an invalid lock field.

```bash
curl -N -X POST localhost:8000/threads/<thread_id>/turns \
  -H "Content-Type: application/json" -d '{"message": "A foggy fishing village"}'
```

Threads live in memory and are lost on restart; saves on disk are not.

## Saves

Stories are **auto-saved** after each turn once a world exists, after a manual edit on **World & Characters**, and after a rewind. Files go to `saves/<story_id>.json` (configurable via `saves_dir` in config). Each file holds the full graph state: story aggregate (including field locks and per-turn summary snapshots), messages, phase, turn, and thread id.

On load, checkpoint state is rebuilt from the saved `Story`.

Autosave replaces the previous file after the new file is complete. If saving fails, the CLI and Streamlit report that changes are only in memory.

## Pipeline overview

1. **World (once)** — Until `story.world` is set, each new user turn starts at `generate_world`. Once extraction succeeds, `finalize_world` stores the `World` in [`Story`](app/state/schemas.py) and sets `phase` to `story`.
2. **Story** — Every turn after that goes to the `story` narrator, which always writes a reply and may additionally flag:
   - **`character_commands`** — one plain-language line per character newly introduced or changed this turn (no ids); routes (in parallel with the below) to `character_agent`, which resolves each command in its own trustcall call against the full character list and either patches an existing character or creates a new one.
   - **`add_event`** — a key event worth archiving; routes (in parallel) to `archive`.
   - Otherwise (no character changes, no event) — falls straight through to `finalize_turn`.

`character_agent` and `archive` fan back into `finalize_turn`, which stamps the summary/event with the current user-message number and appends a summary snapshot.

## Memory

The `Story` aggregate on graph state holds `world`, `characters`, `summary`, `events`, and `turn_summaries`. After a turn flagged with `add_event`, `archive` refreshes `Story.summary` and appends a `StoryEvent`. Every story turn also stores a snapshot of the summary, title, and the user message that produced it. The narrator still reads the latest `summary`. The same aggregate is what gets written to the save file.

Turn numbers are one-based user-message positions, including world setup. Assistant and system messages do not count. The API and saved session's `turn` are derived from the transcript; there is no separate counter.

Rewriting user message N drops that message and every graph message after it, along with events and summary snapshots numbered N or later. The summary and title roll back to the latest retained snapshot, or their initial values if none remains. The replacement message and its reply stay at turn N. The world, characters, and field locks stay.

During story play, `character_agent` handles each of the narrator's plain-language commands with its own trustcall call (inserts enabled) — passing every existing character (tagged with its own id) alongside it — so the model decides, per command, whether to patch an existing character or create a new one. Processing sequentially also means a later command in the same turn can see a character a prior command in that turn just created. Locked fields on a patched character are restored from the previous value, so the narrator cannot overwrite them.

## Top-level graph (`StorytellerState`)

```mermaid
flowchart TD
  START --> nextStart[next_after_start]
  nextStart -->|no_messages| greeting
  nextStart -->|no_world| generate_world
  nextStart -->|world_exists| story
  generate_world --> finalize_world
  finalize_world --> story
  greeting --> END
  story -->|character_commands| character_agent
  story -->|add_event| archive
  story -->|narration failed| END
  character_agent --> finalize_turn
  archive --> finalize_turn
  finalize_turn --> END
```

## World subgraph (`WorldGenerator`)

```mermaid
flowchart TD
  initialize_object --> generate_description
  human_feedback -->|revision| generate_description
  human_feedback -->|done| extract
  generate_description -->|draft| human_feedback
  generate_description -->|approval| extract
  extract -->|success| END
  extract -->|failure| human_feedback
```

## Development

Install dev tools and run the test suite:

```bash
uv sync
uv run pytest
```

Formatting, linting, and tests are handled by pre-commit (black, isort, autoflake, flake8, pytest):

```bash
uv run pre-commit run --all-files
```

CI runs both on every push and pull request.

## Future ideas

- Long-term memory via the MCP memory server (`@modelcontextprotocol/server-memory`)
- Share or export worlds and characters across stories
- Character portrait generation from a description
- Vite + TypeScript frontend alongside the CLI and Streamlit UI
