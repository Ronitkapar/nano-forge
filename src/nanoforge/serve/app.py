from __future__ import annotations

import asyncio
import json
import logging
import threading
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles

from nanoforge.serve.engine import InferenceEngine, ServeSettings
from nanoforge.serve.schemas import GenerateRequest, GenerateResponse, HealthResponse, InfoResponse

logger = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).resolve().parent / "static"
_SENTINEL = object()


def _format_sse(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def create_app(
    engine: InferenceEngine | None = None,
    settings: ServeSettings | None = None,
) -> FastAPI:
    """Create and configure the nano-forge FastAPI inference application."""
    resolved_settings = settings or ServeSettings.from_env()
    active_engine = engine or InferenceEngine(resolved_settings)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        if active_engine.settings.preload and not active_engine.is_loaded:
            await asyncio.to_thread(active_engine.load)
        yield

    application = FastAPI(
        title="nano-forge 88M Inference API",
        version="0.1.0",
        description="Lightweight CPU/GPU FastAPI server for nano-forge-88m Python code generation.",
        lifespan=lifespan,
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )
    application.state.engine = active_engine

    application.mount(
        "/static",
        StaticFiles(directory=str(STATIC_DIR), check_dir=False),
        name="static",
    )

    def _serve_static_html(filename: str) -> Response:
        page_path = STATIC_DIR / filename
        if not page_path.is_file():
            return JSONResponse(
                status_code=404,
                content={"detail": f"UI entrypoint not found at {page_path}"},
            )
        return FileResponse(page_path, media_type="text/html")

    @application.get("/", include_in_schema=False)
    async def index() -> Response:
        return _serve_static_html("index.html")

    @application.get("/playground", include_in_schema=False)
    async def playground() -> Response:
        return _serve_static_html("playground.html")

    @application.get("/health", response_model=HealthResponse)
    async def health() -> HealthResponse:
        return active_engine.health()

    @application.get("/api/info", response_model=InfoResponse)
    async def api_info() -> InfoResponse:
        return active_engine.info()

    @application.post("/api/generate", response_model=GenerateResponse)
    async def api_generate(req: GenerateRequest) -> GenerateResponse:
        if not active_engine.is_loaded:
            raise HTTPException(
                status_code=503,
                detail=active_engine.error or "Model is not loaded yet",
            )
        try:
            return await asyncio.to_thread(active_engine.generate, req)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @application.post("/api/generate/stream")
    async def api_generate_stream(req: GenerateRequest, request: Request) -> StreamingResponse:
        if not active_engine.is_loaded:
            raise HTTPException(
                status_code=503,
                detail=active_engine.error or "Model is not loaded yet",
            )

        loop = asyncio.get_running_loop()
        event_q: asyncio.Queue[Any] = asyncio.Queue()
        stop_event = threading.Event()

        def _push(item: Any) -> None:
            if not loop.is_closed():
                loop.call_soon_threadsafe(event_q.put_nowait, item)

        def _worker() -> None:
            try:
                for event_name, payload in active_engine.stream_generate(
                    req, should_stop=stop_event.is_set
                ):
                    _push((event_name, payload))
            except (RuntimeError, ValueError, OSError, TypeError) as exc:
                _push(("error", {"error": f"{type(exc).__name__}: {exc}"}))
            finally:
                _push(_SENTINEL)

        thread = threading.Thread(target=_worker, daemon=True)
        thread.start()

        async def _event_stream() -> AsyncIterator[str]:
            try:
                while True:
                    if await request.is_disconnected():
                        stop_event.set()
                        break
                    try:
                        item = await asyncio.wait_for(event_q.get(), timeout=0.5)
                    except asyncio.TimeoutError:
                        continue
                    if item is _SENTINEL:
                        break
                    event_name, payload = item
                    yield _format_sse(event_name, payload)
            except asyncio.CancelledError:
                stop_event.set()
                raise
            finally:
                stop_event.set()

        return StreamingResponse(
            _event_stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    return application


app = create_app()
