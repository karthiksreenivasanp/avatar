# SPDX-FileCopyrightText: 2026 Goodsize Inc.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

"""Local-dev CLI: serves a tiny FastAPI app on localhost that lets a browser
peer connect via WebRTC, configure a conversation engine in the UI (OpenAI
Realtime / Cartesia, with credentials kept in the browser's localStorage), and
runs the same stream pipeline as `run-session` but with a `LocalRTC` peer
(aiortc-backed) in place of Daily.

No Daily API key or Daily SDK frontend required, and no OPENAI__API_KEY /
CARTESIA_* env vars: credentials are POSTed per-session and the server mints
short-lived tokens for each.

Sessions are one-at-a-time but reusable: disconnect and click Start again for
a new one.

Invoke via:
    uv run python -m avaturn_live_streamer.local_stream_cli [--host 0.0.0.0] [--port 7860]
"""

import asyncio
import os
import signal
import time
import uuid
from pathlib import Path as _Path
from contextlib import suppress
from enum import Enum
from pathlib import Path
from typing import Annotated, Literal

import httpx
import typer
import uvicorn
from aiortc import RTCConfiguration, RTCPeerConnection, RTCSessionDescription
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, FileResponse
from pydantic import BaseModel

from avaturn_live_streamer.core.logs import get_logger, setup_logging
from avaturn_live_streamer.settings import get_config
from avaturn_live_streamer.types import BackgroundId, RendererAvatarId
from avaturn_live_streamer.clocks import StreamClocks
from avaturn_live_streamer.config import RendererConfig
from avaturn_live_streamer.conversation_engines.builders import (
    BuiltEngine,
    EngineOptions,
    build_engine,
    get_active_sarvam_client,
)
from avaturn_live_streamer.event_bus import EventBus
from avaturn_live_streamer.events import Shutdown
from avaturn_live_streamer.localrtc import (
    LocalRTC,
    LocalRTCWorklet,
    has_turn,
    resolve_ice_servers,
    serialize_ice_servers,
)
from avaturn_live_streamer.localrtc.ice import servers_for_aiortc


def _sanitize_sdp_candidates(sdp: str) -> str:
    """Filter out private internal VPC/Docker RFC1918 candidates from the SDP answer.

    Keeps public IP host candidates, STUN srflx candidates, and Coturn TURN relay candidates.
    This prevents remote clients from wasting ICE connectivity checks on unreachable
    cloud internal private IPs (e.g. 10.x.x.x, 172.17.x.x).
    """
    private_prefixes = (" 10.", " 172.16.", " 172.17.", " 172.18.", " 172.19.", " 172.2", " 172.30.", " 172.31.", " 192.168.", " 127.")
    out: list[str] = []
    for line in sdp.splitlines():
        if line.startswith("a=candidate:"):
            parts = line.split()
            if len(parts) >= 5 and any(parts[4].startswith(p.strip()) for p in private_prefixes):
                continue
        out.append(line)
    return "\r\n".join(out) + ("\r\n" if sdp.endswith(("\n", "\r\n")) else "")
from avaturn_live_streamer.renderer import create_renderer_client_registry
from avaturn_live_streamer.runner import run_stream
from avaturn_live_streamer.types import PixelFormat
from avaturn_live_streamer.worklets.delayed_event import run_delayed_event_worklet
from avaturn_live_streamer.worklets.rendering import RenderingWorklet
from avaturn_live_streamer.worklets.timeout import TimeoutWorklet

_LOGGER = get_logger()

_UI_HTML_PATH = Path(__file__).parent / "local_stream_ui.html"


class _LogLevel(str, Enum):
    DEBUG = "DEBUG"
    INFO = "INFO"


class _SayBody(BaseModel):
    text: str
    session_id: str | None = None


class _LangBody(BaseModel):
    language_code: str
    session_id: str | None = None


class _OfferBody(BaseModel):
    engine: EngineOptions
    sdp: str
    type: Literal["offer"]
    avatar_id: str
    background_id: str
    session_id: str | None = None


_RENDERER_MODEL = "avtrn-1"


def _renderer_base_url() -> str | None:
    cfg = get_config()
    rc = cfg.renderers.renderers.get(_RENDERER_MODEL)
    if rc is None or not rc.lb_or_instance_url:
        return None
    # For `single` mode this is the renderer instance itself; for `load-balanced`
    # mode it's the LB. Both serve /avatars from the renderer registry.
    return rc.lb_or_instance_url.rstrip("/")


class _SessionManager:
    """Manages concurrent WebRTC sessions isolated by session_id."""

    def __init__(self, max_concurrent: int | None = None) -> None:
        if max_concurrent is None:
            # One GPU renders ONE real-time stream. A second concurrent call on a
            # T4 halves the frame rate of both, so default to a single slot.
            max_concurrent = max(1, int(os.environ.get("AVTR1_MAX_SESSIONS", "1")))
        self._max_concurrent = max_concurrent
        self._sessions: dict[str, asyncio.Task[None]] = {}
        self._lock = asyncio.Lock()
        # For idle auto-shutdown: time of server start / last call end.
        self.last_activity = time.monotonic()

    def active_count(self) -> int:
        return sum(1 for t in self._sessions.values() if not t.done())

    def idle_seconds(self) -> float:
        if self.active_count():
            return 0.0
        return time.monotonic() - self.last_activity

    async def claim(self, session_id: str) -> None:
        async with self._lock:
            # If the same session_id reconnects (e.g. refreshed tab), cancel its old task
            if session_id in self._sessions:
                old_task = self._sessions.pop(session_id)
                if not old_task.done():
                    _LOGGER.info("Same user reconnected; cancelling previous task", session_id=session_id)
                    old_task.cancel()
                    with suppress(asyncio.CancelledError, Exception):
                        await old_task

            # Evict completed tasks
            self._sessions = {sid: t for sid, t in self._sessions.items() if not t.done()}

            # If capacity is exceeded, raise 409
            if len(self._sessions) >= self._max_concurrent:
                _LOGGER.info("All slots busy; rejecting incoming call", active_count=len(self._sessions), incoming=session_id)
                raise HTTPException(
                    status_code=409,
                    detail="All avatar call slots are currently busy. Please wait a moment and try again."
                )

    def attach(self, session_id: str, task: asyncio.Task[None]) -> None:
        self._sessions[session_id] = task
        self.last_activity = time.monotonic()

        def _on_done(t: asyncio.Task[None]) -> None:
            self.last_activity = time.monotonic()
            if self._sessions.get(session_id) is t:
                self._sessions.pop(session_id, None)
            if t.cancelled():
                _LOGGER.info("Session cancelled; slot free", session_id=session_id)
            elif (exc := t.exception()) is not None:
                _LOGGER.error("Session failed; slot free", session_id=session_id, error=str(exc))
            else:
                _LOGGER.info("Session ended cleanly; slot free", session_id=session_id)

        task.add_done_callback(_on_done)


async def _run_session(
    *,
    built_engine: BuiltEngine,
    peer: LocalRTC,
    avatar: str,
    background: str,
    idle_timeout: int,
    max_duration: int,
) -> None:
    cfg = get_config()
    renderer_registry = create_renderer_client_registry(cfg.renderers)
    # Build the renderer config directly — the session/avatar DB is not vendored
    # for the localrtc-only slice; `avatar` here is the renderer-side avatar id.
    renderer_config = RendererConfig(
        avatar_id=RendererAvatarId(avatar),
        background_id=BackgroundId(background),
        pixel_format=PixelFormat.YUV_I420,
        model="avtrn-1",
    )
    _engine_config, engine_run = built_engine
    pixel_format = renderer_config.pixel_format

    rendering = RenderingWorklet(renderer_registry, renderer_config)
    peer_worklet = LocalRTCWorklet(peer, pixel_format)
    timeout_worklet = TimeoutWorklet(idle_timeout, max_duration)

    needs_stop = asyncio.Event()

    async def _emit_stop(bus: EventBus, _clock: StreamClocks):
        _ = _clock

        async def _set_stop():
            async with bus.subscribe(Shutdown) as sub:
                bus.ready()
                await sub.get_next()
                needs_stop.set()

        asyncio.create_task(_set_stop())
        await needs_stop.wait()
        await bus.publish(Shutdown())

    try:
        await run_stream(
            rendering.run,
            peer_worklet.run,
            run_delayed_event_worklet,
            engine_run,
            timeout_worklet.run,
            _emit_stop,
        )
    finally:
        await peer.close()


def _make_app(
    *,
    idle_timeout: int,
    max_duration: int,
) -> FastAPI:
    app = FastAPI()
    # The web UI may be served from GitHub Pages (a different origin) and call
    # this backend through a tunnel URL, so allow cross-origin requests.
    # No cookies/credentials are used. Restrict with CORS_ALLOW_ORIGINS="https://you.github.io".
    _origins = [o.strip() for o in os.environ.get("CORS_ALLOW_ORIGINS", "*").split(",") if o.strip()]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=_origins or ["*"],
        allow_methods=["GET", "POST", "HEAD", "OPTIONS"],
        allow_headers=["*"],
        allow_credentials=False,
    )
    session_mgr = _SessionManager()

    @app.get("/healthz")
    async def healthz() -> dict[str, object]:
        """Liveness for the launcher / GitHub Pages status badge."""
        base = _renderer_base_url()
        renderer_ok = False
        if base:
            try:
                async with httpx.AsyncClient(timeout=3.0) as http:
                    renderer_ok = (await http.get(f"{base}/health")).status_code == 200
            except Exception:
                renderer_ok = False
        return {
            "ok": True,
            "renderer": renderer_ok,
            "active_calls": session_mgr.active_count(),
            "idle_seconds": round(session_mgr.idle_seconds()),
            "sarvam_key": bool(os.environ.get("SARVAM_API_KEY")),
            "turn": bool(
                (os.environ.get("TURN_URL") and os.environ.get("TURN_USERNAME")
                 and os.environ.get("TURN_CREDENTIAL"))
                or (os.environ.get("CLOUDFLARE_TURN_KEY_ID") and os.environ.get("CLOUDFLARE_TURN_KEY_TOKEN"))
            ),
        }

    @app.post("/shutdown")
    async def shutdown() -> dict[str, object]:
        """Stop button on the web page: end the GPU session.

        Writes the stop flag the Kaggle launcher's keep-alive loop watches
        (it then stops everything and lets the Kaggle run finish, which
        releases the GPU), and stops this server stack after replying.
        """
        flag = _Path(os.environ.get("AVTR_STOP_FLAG", "/tmp/avtr/STOP"))
        try:
            flag.parent.mkdir(parents=True, exist_ok=True)
            flag.write_text(str(time.time()))
        except OSError as exc:
            _LOGGER.warning("could not write stop flag", error=str(exc))
        _LOGGER.info("shutdown requested from web page")

        def _stop_stack() -> None:
            # Our parent is scripts/run_local_stream.py, which stops the
            # renderer and this streamer on SIGTERM.
            try:
                os.kill(os.getppid(), signal.SIGTERM)
            except OSError:
                pass

        asyncio.get_running_loop().call_later(1.5, _stop_stack)
        return {"ok": True, "stopping": True}

    @app.get("/", response_class=HTMLResponse)
    @app.head("/", response_class=HTMLResponse)
    async def index() -> str:
        # Same page as GitHub Pages; tell it to use same-origin (relative) URLs.
        return _UI_HTML_PATH.read_text(encoding="utf-8").replace(
            "/*__BACKEND_INJECT__*/", "window.__SERVED_BY_BACKEND__ = true;", 1
        )

    @app.get("/avatar-preview")
    @app.head("/avatar-preview")
    async def avatar_preview_route(avatar: str = "maria") -> FileResponse:
        repo_root = Path(__file__).resolve().parent.parent.parent
        storage = Path(os.environ.get("AVTR1_LOCAL_STORAGE") or (repo_root / "artifacts"))
        ref_dir = storage / "main/avatars_artifacts/reference_frames"
        safe = Path(avatar).name  # no path traversal
        ref_path = ref_dir / f"{safe}.png"
        if not ref_path.exists():
            ref_path = ref_dir / "maria.png"
        if ref_path.exists():
            return FileResponse(ref_path, media_type="image/png")
        raise HTTPException(status_code=404, detail="Avatar preview image not found")

    @app.get("/avatars")
    async def avatars_route() -> dict[str, object]:
        """Proxy of the renderer's ``/avatars`` endpoint.

        The renderer auto-discovers loaded avatars and backgrounds at startup;
        we surface both lists to the browser so the user can pick known-good
        ids. The browser UI is solely responsible for what's selected per
        session.
        """
        base = _renderer_base_url()
        result: dict[str, object] = {"avatars": [], "backgrounds": []}
        if not base:
            result["error"] = "renderer URL not configured"
            return result
        try:
            async with httpx.AsyncClient(timeout=5.0) as http:
                r = await http.get(f"{base}/avatars")
                r.raise_for_status()
                data = r.json()
        except Exception as exc:
            _LOGGER.warning("renderer /avatars proxy failed", error=str(exc))
            result["error"] = f"renderer /avatars failed: {exc}"
            return result
        if isinstance(data, dict):
            avatars_list = data.get("avatars")
            if isinstance(avatars_list, list):
                result["avatars"] = [str(a) for a in avatars_list]
            backgrounds_list = data.get("backgrounds")
            if isinstance(backgrounds_list, list):
                result["backgrounds"] = [str(b) for b in backgrounds_list]
        return result

    @app.post("/say")
    async def say_route(body: _SayBody) -> dict[str, str]:
        client = get_active_sarvam_client(body.session_id)
        if client is not None:
            asyncio.create_task(client.synthesize_and_play(body.text))
            return {"status": "ok", "text": body.text}
        raise HTTPException(status_code=400, detail="No active Sarvam engine session")

    @app.post("/chat")
    async def chat_route(body: _SayBody) -> dict[str, str]:
        client = get_active_sarvam_client(body.session_id)
        if client is not None:
            asyncio.create_task(client.chat(body.text))
            return {"status": "ok", "text": body.text}
        raise HTTPException(status_code=400, detail="No active Sarvam engine session")

    @app.get("/session-state")
    async def session_state_route(session_id: str | None = Query(None)) -> dict[str, object]:
        client = get_active_sarvam_client(session_id)
        if client is not None:
            return {
                "active": True,
                "status": client.current_status,
                "user_transcript": client.last_user_transcript,
                "assistant_reply": client.last_assistant_reply,
                "is_speaking": client._is_playing,
                "language": client._config.language_code,
            }
        return {
            "active": False,
            "status": "idle",
            "user_transcript": "",
            "assistant_reply": "",
            "is_speaking": False,
            "language": "ml-IN",
        }

    @app.post("/set-language")
    async def set_language_route(body: _LangBody) -> dict[str, str]:
        client = get_active_sarvam_client(body.session_id)
        if client is not None:
            client.set_language(body.language_code)
            return {"status": "ok", "language_code": body.language_code}
        raise HTTPException(status_code=400, detail="No active Sarvam engine session")

    @app.get("/ice-servers")
    async def ice_servers_route() -> dict[str, object]:
        servers = await resolve_ice_servers()
        # Keep iceTransportPolicy as "all" even when TURN is configured. The
        # probe established that the working pair is server-TURN-relay <->
        # browser-srflx (the browser's home public IP via STUN, reached because
        # the home router is cone NAT). Forcing relay drops srflx from the
        # browser's offer and -- combined with whatever Cloudflare TURN does
        # for relay-to-relay -- aioice never actually starts ICE checks. Letting
        # the browser advertise host + srflx + relay lets ICE pick the path
        # that's known to work.
        return {
            "iceServers": serialize_ice_servers(servers),
            "iceTransportPolicy": "all",
        }

    @app.post("/probe-offer")
    async def probe_offer(body: dict[str, str]) -> dict[str, str]:
        """ICE-only probe: negotiate a PC with policy=all and close it shortly.

        Used by the browser's connectivity check to discover whether the
        selected candidate pair is direct (host/srflx) or relayed (relay), i.e.
        whether the server is actually reachable on UDP from the browser.
        Does NOT touch the session slot or start any pipeline.
        """
        sdp = body.get("sdp")
        type_ = body.get("type")
        if not sdp or type_ != "offer":
            raise HTTPException(status_code=400, detail="missing sdp/type=offer")
        servers = await resolve_ice_servers()
        pc = RTCPeerConnection(
            configuration=RTCConfiguration(iceServers=servers_for_aiortc(servers)),  # policy=all
        )
        await pc.setRemoteDescription(RTCSessionDescription(sdp=sdp, type=type_))
        answer = await pc.createAnswer()
        assert answer is not None
        await pc.setLocalDescription(answer)

        async def _close_later() -> None:
            await asyncio.sleep(15.0)
            try:
                await pc.close()
            except Exception:
                pass

        asyncio.create_task(_close_later())
        local = pc.localDescription
        sdp_out = _sanitize_sdp_candidates(local.sdp)
        return {"sdp": sdp_out, "type": local.type}

    @app.post("/offer")
    async def offer(body: _OfferBody) -> dict[str, str]:
        session_id = body.session_id or f"sess_{uuid.uuid4().hex[:8]}"
        await session_mgr.claim(session_id)

        # Build the conversation engine up front (mints any tokens) so credential
        # / network errors surface as HTTP 4xx/5xx here instead of disappearing
        # into the fire-and-forget session task.
        try:
            built_engine = await build_engine(body.engine, stream_id=session_id)
        except HTTPException:
            raise
        except Exception as exc:
            _LOGGER.warning("engine build failed", error=str(exc))
            raise HTTPException(status_code=400, detail=f"engine build failed: {exc}") from exc

        ice_servers = await resolve_ice_servers()
        pc = RTCPeerConnection(
            configuration=RTCConfiguration(iceServers=servers_for_aiortc(ice_servers))
        )
        peer = LocalRTC(pc)

        # Diagnostic: log the candidate types the browser actually sent us. If
        # the offer doesn't include relay candidates, the wait-for-gathering
        # change on the JS side didn't take effect.
        remote_candidate_lines = [
            line for line in body.sdp.splitlines() if line.startswith("a=candidate:")
        ]
        _LOGGER.info(
            "/offer remote candidates",
            count=len(remote_candidate_lines),
            candidates=remote_candidate_lines,
        )

        await pc.setRemoteDescription(RTCSessionDescription(sdp=body.sdp, type=body.type))
        answer = await pc.createAnswer()
        assert answer is not None
        await pc.setLocalDescription(answer)

        # Allow aiortc to gather STUN and TURN candidates for reliable remote connectivity
        for _ in range(30):
            if pc.iceGatheringState == "complete":
                break
            await asyncio.sleep(0.05)

        # Diagnostic: log the candidates the server gathered.
        local_candidate_lines = [
            line for line in pc.localDescription.sdp.splitlines() if line.startswith("a=candidate:")
        ]
        _LOGGER.info(
            "/offer local candidates",
            count=len(local_candidate_lines),
            candidates=local_candidate_lines,
        )

        chosen_avatar = body.avatar_id.strip()
        if not chosen_avatar:
            raise HTTPException(status_code=400, detail="avatar_id is required")
        chosen_background = body.background_id.strip()
        if not chosen_background:
            raise HTTPException(status_code=400, detail="background_id is required")
        task = asyncio.create_task(
            _run_session(
                built_engine=built_engine,
                peer=peer,
                avatar=chosen_avatar,
                background=chosen_background,
                idle_timeout=idle_timeout,
                max_duration=max_duration,
            )
        )
        session_mgr.attach(session_id, task)

        local = pc.localDescription
        sdp_out = _sanitize_sdp_candidates(local.sdp)
        return {"sdp": sdp_out, "type": local.type}

    return app


def run_local_stream(
    host: Annotated[
        str, typer.Option(help="Bind address (use 0.0.0.0 for remote/Docker)")
    ] = "127.0.0.1",
    port: Annotated[int, typer.Option(help="Local server port")] = 8081,
    idle_timeout: Annotated[int, typer.Option(help="Idle timeout (s)")] = 30,
    max_duration: Annotated[int, typer.Option(help="Max session duration (s)")] = 3600,
    log_level: Annotated[_LogLevel, typer.Option()] = _LogLevel.INFO,
) -> None:
    """Start a local WebRTC streaming session server (aiortc-backed).

    Opens a localhost UI; pick an engine in the browser and click Start.
    Requires aiortc/av (dev dependencies). Does not use Daily.
    """
    cfg = get_config()
    cfg.logging.level = log_level.value
    setup_logging(cfg.logging)

    # httpx logs every renderer request at INFO; demote to WARNING.
    import logging as _logging

    _logging.getLogger("httpx").setLevel(_logging.WARNING)
    _logging.getLogger("httpcore").setLevel(_logging.WARNING)

    if not _UI_HTML_PATH.exists():
        raise RuntimeError(f"UI HTML missing at {_UI_HTML_PATH}")

    app = _make_app(
        idle_timeout=idle_timeout,
        max_duration=max_duration,
    )
    _LOGGER.info("local-stream server starting", host=host, port=port)
    display_host = "127.0.0.1" if host in ("0.0.0.0", "::") else host
    print(f"Open http://{display_host}:{port}/ in your browser (or the host's reachable address).")

    uvicorn.run(app, host=host, port=port, log_level=log_level.value.lower())


if __name__ == "__main__":
    typer.run(run_local_stream)
