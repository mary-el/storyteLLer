# StoryteLLer

![CI](https://github.com/mary-el/storyteLLer/actions/workflows/ci.yml/badge.svg)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

![](media/storyteller_img.png)

Build a world with a narrator, revise it until it feels right, then play through the story. StoryteLLer remembers the cast, key events and a rolling summary.

## Highlights

- **Play locally** with the CLI, Streamlit or FastAPI. All three use the same LangGraph workflow and save format.
- **Direct the story** in Streamlit or over HTTP. Rewrite a previous line, edit the world and cast, and lock fields against automatic changes.
- **Illustrate a scene** with uploaded images or optional image generation for worlds and characters.
- **Choose a chat provider** through one YAML file. The narrator and agents use the same OpenAI-compatible endpoint.

## Setup

Use Python 3.12+ and [uv](https://docs.astral.sh/uv/). Run `uv sync` from the repository root, or install with `pip install -e .` in an active virtual environment. Copy [`.env.example`](.env.example) to `.env` and add the key for your chat provider.

```env
OPENAI_API_KEY=your_key_here
```

Set `llm.base_url` and `llm.model` in [the bundled configuration](app/config/default.yaml) or set `APP_CONFIG_PATH` to your own YAML file. Use `story_narrator.max_previous_events` to limit recent events in the narrator and archive prompts. Older files with `story_update.event_history_length` still load. That key is ignored.

### Image generation settings

Image generation is disabled by default. To enable it, copy the bundled YAML to your own configuration file, add the top-level section below, and set `APP_CONFIG_PATH` to your copy before starting the app. The bundled YAML also includes a commented example. [Bundled configuration](app/config/default.yaml)

```yaml
image_generation:
  model: gpt-image-2.5-sunburst
```

Setting only `model` uses the default prompts. Add `world_prompt` or `character_prompt` under `image_generation` to customize either prompt. Each prompt must contain non-whitespace text and may use its own bare placeholder (`{world}` or `{character}`) to include the saved subject description. Double literal braces as `{{` and `}}`. Unsupported placeholders and malformed braces fail configuration validation.

## Run

### CLI

```bash
uv run python -m app.main
uv run python -m app.main --user-id user123
```

Describe the world, then give feedback or type `done` to approve the draft. If extraction fails, type `done` again or revise the setting. If narration fails, resend your last line, including `done` after approval.

Use `/load` to resume a save. Type `exit` or `quit` to finish. During normal story play, `done` also exits.

### Streamlit

```bash
uv run streamlit run app/ui.py
```

**Chat** shows the transcript and a sidebar with the world, cast, images, summary and events. Use **New Story** to start a fresh thread or **Load a world** to resume a save. **Retry** resubmits a failed turn. **Rewrite** copies a previous line into the composer. Confirming removes that line and everything after it, rolls back events and summaries, and narrates your replacement. The current world and cast stay in place.

**Edit world & characters** opens the editor. Add or delete characters, edit text, and lock fields against automatic changes. You can still edit a locked field yourself. **Save world** and **Save character** apply text, locks and any staged upload or clear together. The next turn uses those changes.

- Upload a still PNG, JPEG or WebP, or choose **Clear image** to stage removal. **Undo clear** cancels removal. Click a saved image to download it.
- **Generate image** uses the last saved details. Resolve any staged upload or clear first. Edit **Generation prompt** for a one-time override or use **Reset prompt** to restore the default. A failed generation keeps your attachment and drafts.
- **Back to Chat** asks before discarding unsaved edits. Choose **Keep editing** or **Discard and leave**. Reloading or closing the tab can discard drafts.

### HTTP API

```bash
uv run uvicorn app.api:app --reload
```

A FastAPI wrapper around `Storyteller`. Interactive docs are at `http://localhost:8000/docs`. An optional `X-User-Id` header selects the user (default `1`). CORS origins come from `STORYTELLER_CORS_ORIGINS` (comma-separated, default `http://localhost:5173`).

| Method | Path | Purpose |
| --- | --- | --- |
| `POST` | `/threads` | Start a thread and receive `thread_id` and the greeting |
| `POST` | `/threads/{thread_id}/turns` | Send `{"message": "..."}` and stream the turn over SSE |
| `GET` | `/threads/{thread_id}/state` | Phase, turn, story, pending prompt, chat history (each message includes `id`) |
| `POST` | `/threads/{thread_id}/rewind` | Send `{"user_message_id": "..."}` to drop that line and all later messages without narrating |
| `PATCH` | `/threads/{thread_id}/world` | Replace the world and its locked fields |
| `PUT`, `GET`, `DELETE` | `/threads/{thread_id}/world/image` | Upload, fetch, or clear the world image |
| `POST` | `/threads/{thread_id}/world/image/generate` | Generate and attach a world image from the saved description, or from an optional `{"prompt": "..."}` body |
| `GET` | `/threads/{thread_id}/world/image/prompt` | The default prompt generation would use for the saved world |
| `POST` | `/threads/{thread_id}/characters` | Append a character with a server-assigned `object_id` |
| `PATCH` | `/threads/{thread_id}/characters/{object_id}` | Replace one character and its locked fields |
| `PUT`, `GET`, `DELETE` | `/threads/{thread_id}/characters/{object_id}/image` | Upload, fetch, or clear a character image |
| `POST` | `/threads/{thread_id}/characters/{object_id}/image/generate` | Generate and attach a character portrait from the saved appearance, or from an optional `{"prompt": "..."}` body |
| `GET` | `/threads/{thread_id}/characters/{object_id}/image/prompt` | The default prompt generation would use for the saved character |
| `DELETE` | `/threads/{thread_id}/characters/{object_id}` | Remove one character |
| `GET` | `/saves` | List saved stories, newest first |
| `POST` | `/saves/{story_id}/resume` | Load a save into a new thread |

A turn streams `node` events as graph steps finish, then a `message` with `text` and `awaiting_feedback` or an `error`, then `done`. Retry a failed submission by sending it again. A failed draft or revision leaves the transcript unchanged. An approved world stays in the thread if the opening narration fails.

Thread state includes the active wizard transcript, message IDs and any pending prompt. Rewind uses a user message ID. An unknown or non-user ID returns `404`. Send the replacement with the turns route. Rewinding wizard feedback keeps the earlier draft available for revision.

World and character patches replace text and locks. Omitted text fields use their schema defaults, omitted locks become an empty list and existing images stay attached. Character creation accepts an empty body. Deletion preserves the order of the remaining cast. Invalid lock fields return `422`.

Edits and rewinds return the same fields as `GET /threads/{thread_id}/state`. If autosave fails, the response or turn's `message` event also includes `save_warning`. A concurrent write to the same thread returns `409`. While the wizard awaits feedback, story edits are disabled.

Image uploads take one multipart `file` up to 10 MiB and 20 megapixels. Fetching an image returns its bytes with the matching media type or `404` if unavailable. Clearing sets the reference to `null` and can be repeated.

Generation needs a save directory, `image_generation` settings and an OpenAI API key. The default prompt uses the subject's saved text fields, skipping blank and `Unknown` values. It requires a world description or character appearance. Fetch that prompt with `GET .../image/prompt` or pass `{"prompt": "..."}` to override it for one request. A generation failure keeps the current attachment.

| Generation status | Cause |
| --- | --- |
| `404` | Thread, world or character missing |
| `409` | Thread busy, chat step pending, generation disabled or no save directory |
| `422` | Missing description or appearance for the default prompt, or a blank override |
| `502` | Provider failure or invalid image |
| `504` | Provider timeout after 180 seconds |
| `500` | Image file could not be written |

After starting a thread, replace `<thread_id>` with its ID to send the first turn.

```bash
curl -N -X POST "localhost:8000/threads/<thread_id>/turns" \
  -H "Content-Type: application/json" -d '{"message": "A foggy fishing village"}'
```

## Saves

Live threads belong to the running process. To switch interfaces or continue after a restart, resume the story from the same `saves_dir` (default `saves`). Once a world exists, successful turns, edits and rewinds autosave to `<story_id>.json`. The file contains the story, transcript, phase and save metadata. Loading rebuilds the thread and counts player messages, including wizard feedback, to determine the turn.

Keep `<story_id>.images/` beside the JSON when copying a save. The world and characters store filenames. Clearing or replacing an attachment keeps the old file on disk.

If autosave fails, the previous file stays intact. The current thread retains your changes in memory. The next successful save writes them to disk.

## Pipeline overview

The CLI, Streamlit and FastAPI use the same [`Storyteller` service](app/graph.py). Each thread has its own LangGraph checkpoint. `tell_stream` uses that checkpoint to decide whether to draft a world, resume feedback or narrate a story turn. The CLI reads the final result, Streamlit shows live previews, and FastAPI streams progress over SSE.

- **Read** with `get_session_view`. A [`SessionView`](app/state/schemas.py) contains the story, phase, turn, chat messages, feedback status and pending prompt. During world creation it includes the paused wizard's transcript. `get_state` returns the JSON representation.
- **Edit** through `update_world`, `add_character`, `update_character` and `remove_character`. Streamlit and FastAPI share these operations. Edits and rewinds return a `MutationResult` with the view from the checkpoint used for autosave and any save warning.
- **Manage images** with [shared validation and storage](app/images.py). The [generation module](app/image_generation.py) builds the prompt, calls the provider and stores the image. `Storyteller` attaches the filename to the selected world or character after storage succeeds.

## Memory

The [narrator](app/story_workflow.py) reads the current world and cast from `Story`, along with the rolling summary and recent events. The world creation message signals that play can begin. Older saves containing a full world description in that message are normalized for model input without changing the transcript.

[Rewind](app/history.py) removes the selected player message, later messages, and events and summary snapshots from that turn onward. The title and summary revert to the last retained snapshot or their initial values. The world, cast, locks and attachments stay intact.

## Top-level graph (`StorytellerState`)

```mermaid
flowchart TD
  START --> nextStart[next_after_start]
  nextStart -->|fresh thread| greeting
  nextStart -->|world input| generate_world
  nextStart -->|world exists| story
  generate_world --> finalize_world
  finalize_world --> story
  greeting --> END
  story -->|character_commands| character_agent
  story -->|add_event| archive
  story -->|no commands or event| finalize_turn
  story -->|narration failed| END
  character_agent --> finalize_turn
  archive --> finalize_turn
  finalize_turn --> END
```

The [character agent](app/agents/character_agent.py) processes commands in order so each can see earlier changes. It restores locked fields on automatic updates. The archive branch can run in parallel. `finalize_turn` records any event and one title and summary snapshot per successful story turn.

## World subgraph (`WorldGenerator`)

```mermaid
flowchart TD
  START --> initialize_object
  initialize_object --> generate_description
  human_feedback -->|revision| generate_description
  human_feedback -->|done| extract
  generate_description -->|draft| human_feedback
  generate_description -->|approval| extract
  extract -->|success| END
  extract -->|extraction failed| human_feedback
```

## Development

```bash
uv sync --dev
uv run pytest -q
uv run pre-commit run --all-files
```

The [pre-commit hooks](.pre-commit-config.yaml) run Black, isort, autoflake, flake8 and pytest. Tests stub the model providers and disable tracing.

## Future ideas

- Search long-term memory across stories with an MCP memory server.
- Share or export worlds and characters across stories.
- Add a Vite and TypeScript client for the HTTP API.
