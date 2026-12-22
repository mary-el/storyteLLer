"""HTTP API for storyteLLer: threads, SSE-streamed turns, story edits, and saves.

Run with: uv run uvicorn app.api:app --reload
"""

from __future__ import annotations

import asyncio
import json
import os
import uuid
from contextlib import asynccontextmanager
from typing import Annotated, Any, AsyncGenerator, AsyncIterator, Optional

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, RedirectResponse, StreamingResponse
from pydantic import BaseModel, Field, field_validator
from python_multipart.exceptions import MultipartParseError
from starlette.datastructures import UploadFile
from starlette.formparsers import MultiPartException, MultiPartParser

from app import image_generation, images, persistence
from app.graph import Storyteller, ThreadNotFound
from app.startup import startup
from app.state.schemas import Character, ChatMessage, Story, World, coerce_story
from app.utils import logger

_DEFAULT_CORS_ORIGINS = "http://localhost:5173"
_MAX_IMAGE_REQUEST_BYTES = images.MAX_IMAGE_BYTES + 64 * 1024
_IMAGE_UPLOAD_SCHEMA = {
    "requestBody": {
        "required": True,
        "content": {
            "multipart/form-data": {
                "schema": {
                    "type": "object",
                    "required": ["file"],
                    "properties": {"file": {"type": "string", "format": "binary"}},
                }
            }
        },
    }
}


class ThreadCreated(BaseModel):
    thread_id: str
    greeting: str


class TurnRequest(BaseModel):
    message: str = Field(min_length=1)


class RewindRequest(BaseModel):
    user_message_id: str = Field(min_length=1)


class ImageGenerateRequest(BaseModel):
    prompt: str | None = Field(
        None,
        description="Replaces the composed prompt for this generation only. Not saved.",
    )


class ImagePrompt(BaseModel):
    prompt: str


class ThreadState(BaseModel):
    phase: str
    turn: int
    story: Optional[dict[str, Any]]
    awaiting_feedback: bool
    pending_prompt: Optional[str]
    messages: list[ChatMessage]


class UpdatedThreadState(ThreadState):
    save_warning: str | None = None


class SaveInfo(BaseModel):
    story_id: str
    title: str
    saved_at: str
    phase: str
    turn: int


class ResumedThread(BaseModel):
    thread_id: str
    state: ThreadState


def _known_lock_fields(names: list[str], model: type[BaseModel]) -> list[str]:
    unknown = [name for name in names if name == "image" or name not in model.model_fields]
    if unknown:
        raise ValueError(f"Unknown lock fields: {', '.join(unknown)}")
    return names


class WorldUpdate(BaseModel):
    """World text and lock replacement, matching the editor's Save world action."""

    world: World
    world_locked_fields: list[str] = []

    @field_validator("world_locked_fields")
    @classmethod
    def locks_are_world_fields(cls, names: list[str]) -> list[str]:
        return _known_lock_fields(names, World)


class CharacterUpdate(BaseModel):
    """Character text and lock replacement, matching the editor's Save character action."""

    character: Character
    locked_fields: list[str] = []

    @field_validator("locked_fields")
    @classmethod
    def locks_are_character_fields(cls, names: list[str]) -> list[str]:
        return _known_lock_fields(names, Character)


class CharacterCreate(BaseModel):
    """A new character appended to the cast. The server assigns object_id."""

    character: Character = Field(default_factory=Character)
    locked_fields: list[str] = []

    @field_validator("locked_fields")
    @classmethod
    def locks_are_character_fields(cls, names: list[str]) -> list[str]:
        return _known_lock_fields(names, Character)


def get_storyteller(request: Request) -> Storyteller:
    return request.app.state.storyteller


StorytellerDep = Annotated[Storyteller, Depends(get_storyteller)]
UserIdHeader = Annotated[str, Header()]


def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


async def _read_image_upload(request: Request) -> bytes:
    invalid_form = "Send one image in the multipart file field."
    media_type = request.headers.get("content-type", "").partition(";")[0].strip().lower()
    if media_type != "multipart/form-data":
        raise HTTPException(status_code=422, detail=invalid_form)

    async def bounded_stream() -> AsyncGenerator[bytes, None]:
        received = 0
        async for chunk in request.stream():
            received += len(chunk)
            if received > _MAX_IMAGE_REQUEST_BYTES:
                raise HTTPException(status_code=413, detail="Image upload exceeds 10 MiB.")
            yield chunk

    # Bound the stream before multipart parsing can spool it to disk.
    try:
        form = await MultiPartParser(
            request.headers, bounded_stream(), max_files=1, max_fields=0
        ).parse()
    except (MultiPartException, MultipartParseError):
        raise HTTPException(status_code=422, detail=invalid_form) from None
    try:
        file = form.get("file")
        if not isinstance(file, UploadFile):
            raise HTTPException(status_code=422, detail=invalid_form)
        data = await file.read(images.MAX_IMAGE_BYTES + 1)
        if len(data) > images.MAX_IMAGE_BYTES:
            raise HTTPException(status_code=413, detail="Image upload exceeds 10 MiB.")
        return data
    finally:
        await form.close()


ImageUpload = Annotated[bytes, Depends(_read_image_upload)]


def _story_with_world(state: dict) -> Story:
    story = coerce_story(state["story"])
    if story is None or story.world is None:
        raise HTTPException(status_code=404, detail="No world yet. Create one in Chat first.")
    return story


def _image_target(story: Story, object_id: str | None) -> World | Character:
    if object_id is None:
        assert story.world is not None
        return story.world
    for entry in story.characters:
        if entry.object_id == object_id:
            return entry.character
    raise HTTPException(status_code=404, detail=f"Character '{object_id}' not found")


def create_app(storyteller: Optional[Storyteller] = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if getattr(app.state, "storyteller", None) is None:
            app.state.storyteller = Storyteller()
        yield

    app = FastAPI(title="storyteLLer", lifespan=lifespan)
    app.state.storyteller = storyteller
    app.state.thread_locks = {}

    origins = os.getenv("STORYTELLER_CORS_ORIGINS", _DEFAULT_CORS_ORIGINS)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[o.strip() for o in origins.split(",") if o.strip()],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def thread_lock(thread_id: str) -> asyncio.Lock:
        return app.state.thread_locks.setdefault(thread_id, asyncio.Lock())

    async def require_state(
        st: Storyteller, user_id: str, thread_id: str, *, save_warning: str | None = None
    ) -> dict:
        state = await st.get_state(user_id, thread_id)
        if state is None:
            raise HTTPException(status_code=404, detail=f"Thread '{thread_id}' not found")
        return {**state, "save_warning": save_warning} if save_warning else state

    @asynccontextmanager
    async def editable_story(st: Storyteller, user_id: str, thread_id: str):
        """Yield a detached story from the serialized state while holding the turn lock."""
        await require_state(st, user_id, thread_id)
        lock = thread_lock(thread_id)
        if lock.locked():
            raise HTTPException(status_code=409, detail="A turn is already in progress")
        async with lock:
            state = await require_state(st, user_id, thread_id)
            if state["awaiting_feedback"]:
                raise HTTPException(
                    status_code=409,
                    detail="Finish the current step in Chat before editing.",
                )
            yield _story_with_world(state)

    async def attach_image(
        st: Storyteller,
        user_id: str,
        thread_id: str,
        data: bytes,
        object_id: str | None = None,
    ) -> dict:
        async with editable_story(st, user_id, thread_id) as story:
            target = _image_target(story, object_id)
            if st.saves_dir is None:
                raise HTTPException(
                    status_code=409, detail="Image uploads require a save directory."
                )
            try:
                filename = await asyncio.to_thread(
                    images.save_image, st.saves_dir, story.story_id, data
                )
            except images.InvalidImage as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from None
            except OSError as exc:
                logger.error(f"Could not save story image: {exc}")
                raise HTTPException(status_code=500, detail="Could not save image.") from None

            target.image = filename
            warning = await st.update_story(story, user_id, thread_id)
            return await require_state(st, user_id, thread_id, save_warning=warning)

    async def image_prompt(
        st: Storyteller, user_id: str, thread_id: str, object_id: str | None = None
    ) -> dict:
        """Return the default prompt that generation would use for the saved description."""
        story = _story_with_world(await require_state(st, user_id, thread_id))
        target = _image_target(story, object_id)
        try:
            return {"prompt": st.compose_image_prompt(target)}
        except image_generation.ImageGenerationUnavailable as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from None
        except image_generation.MissingImageDescription as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from None

    async def generate_image(
        st: Storyteller,
        user_id: str,
        thread_id: str,
        object_id: str | None = None,
        prompt: str | None = None,
    ) -> dict:
        """Generate and attach a world or character image while holding the edit lock."""
        async with editable_story(st, user_id, thread_id) as story:
            _image_target(story, object_id)  # 404 before any generation
            try:
                if object_id is None:
                    updated = await st.generate_world_image(story, prompt=prompt)
                else:
                    updated = await st.generate_character_image(story, object_id, prompt=prompt)
            except image_generation.ImageGenerationUnavailable as exc:
                raise HTTPException(status_code=409, detail=str(exc)) from None
            except image_generation.MissingImageDescription as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from None
            except image_generation.ImageTimeoutError:
                raise HTTPException(status_code=504, detail="Image generation timed out.") from None
            except image_generation.ImageGenerationError as exc:
                logger.error(f"Image generation failed: {exc}")
                raise HTTPException(
                    status_code=502, detail="Image generation failed. Try again later."
                ) from None
            except OSError as exc:
                logger.error(f"Could not save generated image: {exc}")
                raise HTTPException(status_code=500, detail="Could not save image.") from None
            warning = await st.update_story(updated, user_id, thread_id)
            return await require_state(st, user_id, thread_id, save_warning=warning)

    async def read_image(
        st: Storyteller, user_id: str, thread_id: str, object_id: str | None = None
    ) -> FileResponse:
        story = _story_with_world(await require_state(st, user_id, thread_id))
        filename = _image_target(story, object_id).image
        if filename is not None and st.saves_dir is not None:
            asset = await asyncio.to_thread(
                images.find_image, st.saves_dir, story.story_id, filename
            )
            if asset is not None:
                path, media_type = asset
                return FileResponse(
                    path, media_type=media_type, headers={"Cache-Control": "no-store"}
                )
        raise HTTPException(status_code=404, detail="Image not found.")

    async def clear_image(
        st: Storyteller, user_id: str, thread_id: str, object_id: str | None = None
    ) -> dict:
        async with editable_story(st, user_id, thread_id) as story:
            _image_target(story, object_id).image = None
            warning = await st.update_story(story, user_id, thread_id)
            return await require_state(st, user_id, thread_id, save_warning=warning)

    @app.get("/", include_in_schema=False)
    async def root() -> RedirectResponse:
        return RedirectResponse(url="/docs")

    @app.get("/health")
    async def health() -> dict:
        return {"status": "ok"}

    @app.post("/threads", response_model=ThreadCreated, status_code=201)
    async def create_thread(
        st: StorytellerDep,
        x_user_id: UserIdHeader = "1",
    ) -> ThreadCreated:
        thread_id = str(uuid.uuid4())
        greeting = await st.init(x_user_id, thread_id)
        return ThreadCreated(thread_id=thread_id, greeting=greeting)

    @app.get("/threads/{thread_id}/state", response_model=ThreadState)
    async def read_state(
        thread_id: str,
        st: StorytellerDep,
        x_user_id: UserIdHeader = "1",
    ) -> dict:
        return await require_state(st, x_user_id, thread_id)

    @app.post("/threads/{thread_id}/turns")
    async def send_turn(
        thread_id: str,
        body: TurnRequest,
        st: StorytellerDep,
        x_user_id: UserIdHeader = "1",
    ) -> StreamingResponse:
        await require_state(st, x_user_id, thread_id)
        lock = thread_lock(thread_id)
        if lock.locked():
            raise HTTPException(status_code=409, detail="A turn is already in progress")
        # Held for the whole stream so concurrent turns on one thread are rejected, not queued.
        await lock.acquire()

        async def events() -> AsyncIterator[str]:
            try:
                async for event in st.tell_stream(body.message, x_user_id, thread_id):
                    yield _sse(event["type"], event)
                yield _sse("done", {})
            finally:
                lock.release()

        return StreamingResponse(
            events(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.post(
        "/threads/{thread_id}/rewind",
        response_model=UpdatedThreadState,
        response_model_exclude_unset=True,
    )
    async def rewind(
        thread_id: str,
        body: RewindRequest,
        st: StorytellerDep,
        x_user_id: UserIdHeader = "1",
    ) -> dict:
        lock = thread_lock(thread_id)
        if lock.locked():
            raise HTTPException(status_code=409, detail="A turn is already in progress")
        async with lock:
            try:
                result = await st.rewind_to_user_message(x_user_id, thread_id, body.user_message_id)
            except ThreadNotFound:
                app.state.thread_locks.pop(thread_id, None)
                raise HTTPException(
                    status_code=404, detail=f"Thread '{thread_id}' not found"
                ) from None
            except KeyError:
                raise HTTPException(
                    status_code=404,
                    detail=f"Message '{body.user_message_id}' not found",
                ) from None
            state = result.view.model_dump(mode="json")
            if result.save_warning:
                state["save_warning"] = result.save_warning
            return state

    @app.patch(
        "/threads/{thread_id}/world",
        response_model=UpdatedThreadState,
        response_model_exclude_unset=True,
    )
    async def update_world(
        thread_id: str,
        body: WorldUpdate,
        st: StorytellerDep,
        x_user_id: UserIdHeader = "1",
    ) -> dict:
        async with editable_story(st, x_user_id, thread_id) as story:
            assert story.world is not None
            world = body.world.model_copy(update={"image": story.world.image})
            updated = story.model_copy(
                update={"world": world, "world_locked_fields": body.world_locked_fields}
            )
            warning = await st.update_story(updated, x_user_id, thread_id)
            return await require_state(st, x_user_id, thread_id, save_warning=warning)

    @app.patch(
        "/threads/{thread_id}/characters/{object_id}",
        response_model=UpdatedThreadState,
        response_model_exclude_unset=True,
    )
    async def update_character(
        thread_id: str,
        object_id: str,
        body: CharacterUpdate,
        st: StorytellerDep,
        x_user_id: UserIdHeader = "1",
    ) -> dict:
        async with editable_story(st, x_user_id, thread_id) as story:
            try:
                updated = story.update_character(object_id, body.character, body.locked_fields)
            except KeyError:
                raise HTTPException(
                    status_code=404, detail=f"Character '{object_id}' not found"
                ) from None
            warning = await st.update_story(updated, x_user_id, thread_id)
            return await require_state(st, x_user_id, thread_id, save_warning=warning)

    @app.post(
        "/threads/{thread_id}/characters",
        response_model=UpdatedThreadState,
        response_model_exclude_unset=True,
        status_code=201,
    )
    async def create_character(
        thread_id: str,
        body: CharacterCreate,
        st: StorytellerDep,
        x_user_id: UserIdHeader = "1",
    ) -> dict:
        async with editable_story(st, x_user_id, thread_id) as story:
            updated = story.add_character(body.character, body.locked_fields)
            warning = await st.update_story(updated, x_user_id, thread_id)
            return await require_state(st, x_user_id, thread_id, save_warning=warning)

    @app.delete(
        "/threads/{thread_id}/characters/{object_id}",
        response_model=UpdatedThreadState,
        response_model_exclude_unset=True,
    )
    async def delete_character(
        thread_id: str,
        object_id: str,
        st: StorytellerDep,
        x_user_id: UserIdHeader = "1",
    ) -> dict:
        async with editable_story(st, x_user_id, thread_id) as story:
            try:
                updated = story.remove_character(object_id)
            except KeyError:
                raise HTTPException(
                    status_code=404, detail=f"Character '{object_id}' not found"
                ) from None
            warning = await st.update_story(updated, x_user_id, thread_id)
            return await require_state(st, x_user_id, thread_id, save_warning=warning)

    @app.put(
        "/threads/{thread_id}/world/image",
        response_model=UpdatedThreadState,
        response_model_exclude_unset=True,
        openapi_extra=_IMAGE_UPLOAD_SCHEMA,
    )
    async def upload_world_image(
        thread_id: str, file: ImageUpload, st: StorytellerDep, x_user_id: UserIdHeader = "1"
    ) -> dict:
        return await attach_image(st, x_user_id, thread_id, file)

    @app.put(
        "/threads/{thread_id}/characters/{object_id}/image",
        response_model=UpdatedThreadState,
        response_model_exclude_unset=True,
        openapi_extra=_IMAGE_UPLOAD_SCHEMA,
    )
    async def upload_character_image(
        thread_id: str,
        object_id: str,
        file: ImageUpload,
        st: StorytellerDep,
        x_user_id: UserIdHeader = "1",
    ) -> dict:
        return await attach_image(st, x_user_id, thread_id, file, object_id)

    @app.post(
        "/threads/{thread_id}/world/image/generate",
        response_model=UpdatedThreadState,
        response_model_exclude_unset=True,
    )
    async def generate_world_image(
        thread_id: str,
        st: StorytellerDep,
        x_user_id: UserIdHeader = "1",
        body: ImageGenerateRequest | None = None,
    ) -> dict:
        return await generate_image(st, x_user_id, thread_id, prompt=body.prompt if body else None)

    @app.get("/threads/{thread_id}/world/image/prompt", response_model=ImagePrompt)
    async def read_world_image_prompt(
        thread_id: str, st: StorytellerDep, x_user_id: UserIdHeader = "1"
    ) -> dict:
        return await image_prompt(st, x_user_id, thread_id)

    @app.get("/threads/{thread_id}/characters/{object_id}/image/prompt", response_model=ImagePrompt)
    async def read_character_image_prompt(
        thread_id: str, object_id: str, st: StorytellerDep, x_user_id: UserIdHeader = "1"
    ) -> dict:
        return await image_prompt(st, x_user_id, thread_id, object_id)

    @app.post(
        "/threads/{thread_id}/characters/{object_id}/image/generate",
        response_model=UpdatedThreadState,
        response_model_exclude_unset=True,
    )
    async def generate_character_image(
        thread_id: str,
        object_id: str,
        st: StorytellerDep,
        x_user_id: UserIdHeader = "1",
        body: ImageGenerateRequest | None = None,
    ) -> dict:
        return await generate_image(
            st, x_user_id, thread_id, object_id, prompt=body.prompt if body else None
        )

    @app.get("/threads/{thread_id}/world/image", response_class=FileResponse)
    async def read_world_image(
        thread_id: str, st: StorytellerDep, x_user_id: UserIdHeader = "1"
    ) -> FileResponse:
        return await read_image(st, x_user_id, thread_id)

    @app.get("/threads/{thread_id}/characters/{object_id}/image", response_class=FileResponse)
    async def read_character_image(
        thread_id: str, object_id: str, st: StorytellerDep, x_user_id: UserIdHeader = "1"
    ) -> FileResponse:
        return await read_image(st, x_user_id, thread_id, object_id)

    @app.delete(
        "/threads/{thread_id}/world/image",
        response_model=UpdatedThreadState,
        response_model_exclude_unset=True,
    )
    async def clear_world_image(
        thread_id: str, st: StorytellerDep, x_user_id: UserIdHeader = "1"
    ) -> dict:
        return await clear_image(st, x_user_id, thread_id)

    @app.delete(
        "/threads/{thread_id}/characters/{object_id}/image",
        response_model=UpdatedThreadState,
        response_model_exclude_unset=True,
    )
    async def clear_character_image(
        thread_id: str, object_id: str, st: StorytellerDep, x_user_id: UserIdHeader = "1"
    ) -> dict:
        return await clear_image(st, x_user_id, thread_id, object_id)

    @app.get("/saves", response_model=list[SaveInfo])
    async def list_saves(st: StorytellerDep) -> list[dict]:
        if not st.saves_dir:
            return []
        return persistence.list_saves(st.saves_dir)

    @app.post("/saves/{story_id}/resume", response_model=ResumedThread)
    async def resume_save(
        story_id: str,
        st: StorytellerDep,
        x_user_id: UserIdHeader = "1",
    ) -> dict:
        path = persistence.find_save(st.saves_dir, story_id) if st.saves_dir else None
        if path is None:
            raise HTTPException(status_code=404, detail=f"Save '{story_id}' not found")
        thread_id = str(uuid.uuid4())
        await st.load(persistence.load_story(path), x_user_id, thread_id)
        return {"thread_id": thread_id, "state": await require_state(st, x_user_id, thread_id)}

    return app


startup()
app = create_app()
