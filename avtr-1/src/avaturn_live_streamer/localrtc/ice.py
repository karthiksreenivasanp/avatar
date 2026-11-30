# SPDX-FileCopyrightText: 2026 Goodsize Inc.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

"""Resolve ICE servers (STUN/TURN) for local-stream sessions.

Order of preference (first match wins for TURN; STUN is always included):

1. **Manual TURN**: `TURN_URL` (+ optional `TURN_USERNAME`, `TURN_CREDENTIAL`).
   Use with a self-hosted coturn or any standard TURN server.
2. **Cloudflare TURN**: `CLOUDFLARE_TURN_KEY_ID` + `CLOUDFLARE_TURN_KEY_TOKEN`.
   Auto-fetches short-lived credentials from Cloudflare's TURN service.
3. **STUN-only fallback**: public STUN servers. Sufficient only if the
   server has a public IP and outbound UDP works. On Kaggle / Colab (NAT,
   no inbound ports) a TURN relay is required for reliable video.

`STUN_URL` overrides the STUN entry.

The server side (aiortc) can use only ONE TURN url -- the first acceptable one
in the list. ``servers_for_aiortc`` reorders TURN urls according to
``AVTR1_SERVER_TURN`` (``udp`` | ``tcp`` | ``tls``; default ``udp``) so a
container whose outbound UDP is blocked can still relay over TLS on port 443.
The browser always receives the full, unmodified list.
"""

import functools
import os
from typing import TypedDict

import httpx
from aiortc import RTCIceServer

from avaturn_live_streamer.core.logs import get_logger

# Optimize aioice candidate gathering and prevent STUN timeout socket crashes:
try:
    import aioice.ice
    _orig_get_host_addresses = aioice.ice.get_host_addresses

    def _fast_get_host_addresses(use_ipv4: bool = True, use_ipv6: bool = False) -> list[str]:
        raw = _orig_get_host_addresses(use_ipv4=use_ipv4, use_ipv6=use_ipv6)
        filtered = [
            ip for ip in raw
            if not ip.startswith(("172.17.", "172.18.", "172.19.", "10."))
        ]
        return filtered if filtered else raw

    aioice.ice.get_host_addresses = _fast_get_host_addresses

    _orig_get_component_candidates = aioice.Connection.get_component_candidates

    @functools.wraps(_orig_get_component_candidates)
    async def _fast_get_component_candidates(self, component: int, addresses: list[str], timeout: int = 3):
        return await _orig_get_component_candidates(self, component, addresses, timeout=timeout)

    aioice.Connection.get_component_candidates = _fast_get_component_candidates
except Exception:
    pass

try:
    import aioice.stun
    _orig_stun_retry = aioice.stun.Transaction._Transaction__retry

    def _safe_stun_retry(self):
        try:
            protocol = getattr(self, "_Transaction__protocol", None)
            transport = getattr(protocol, "transport", None) if protocol is not None else None
            if transport is None or getattr(transport, "is_closing", lambda: False)():
                return
            _orig_stun_retry(self)
        except Exception:
            pass

    aioice.stun.Transaction._Transaction__retry = _safe_stun_retry
except Exception:
    pass



class IceServerJson(TypedDict, total=False):
    urls: list[str]
    username: str
    credential: str


def serialize_ice_servers(servers: list[RTCIceServer]) -> list[IceServerJson]:
    """JSON-serializable form of aiortc ``RTCIceServer`` for the browser."""
    out: list[IceServerJson] = []
    for s in servers:
        urls = s.urls if isinstance(s.urls, list) else [s.urls]
        entry: IceServerJson = {"urls": urls}
        if s.username is not None:
            entry["username"] = s.username
        if s.credential is not None:
            entry["credential"] = s.credential
        out.append(entry)
    return out


def has_turn(servers: list[RTCIceServer]) -> bool:
    for s in servers:
        urls = s.urls if isinstance(s.urls, list) else [s.urls]
        if any(u.startswith(("turn:", "turns:")) for u in urls):
            return True
    return False

_LOGGER = get_logger()

_CLOUDFLARE_TURN_CREDENTIALS_URL = (
    "https://rtc.live.cloudflare.com/v1/turn/keys/{kid}/credentials/generate"
)
_DEFAULT_STUN = "stun:stun.l.google.com:19302"


async def _fetch_cloudflare(
    kid: str, token: str, *, ttl_seconds: int = 86400
) -> list[RTCIceServer]:
    url = _CLOUDFLARE_TURN_CREDENTIALS_URL.format(kid=kid)
    async with httpx.AsyncClient(timeout=10.0) as http:
        r = await http.post(
            url,
            headers={"Authorization": f"Bearer {token}"},
            json={"ttl": ttl_seconds},
        )
        r.raise_for_status()
        body = r.json()

    ice = body.get("iceServers")
    if not ice:
        raise RuntimeError(f"Cloudflare TURN response missing iceServers: {body!r}")
    # `/credentials/generate` returns one object; `/generate-ice-servers` a list.
    entries = ice if isinstance(ice, list) else [ice]
    out: list[RTCIceServer] = []
    for e in entries:
        urls = e.get("urls") if isinstance(e, dict) else None
        if not urls:
            continue
        urls = urls if isinstance(urls, list) else [urls]
        # Port 53 is blocked by browsers and, with non-trickle ICE, only adds a
        # gathering timeout.
        urls = [u for u in urls if ":53?" not in u and not u.endswith(":53")]
        if urls:
            out.append(
                RTCIceServer(urls=urls, username=e.get("username"), credential=e.get("credential"))
            )
    if not out:
        raise RuntimeError(f"Cloudflare TURN response missing urls: {ice!r}")
    return out


_TRANSPORT_RANK: dict[str, list[str]] = {
    # first entry = most preferred
    "udp": ["udp", "tcp", "tls"],
    "tcp": ["tcp", "tls", "udp"],
    "tls": ["tls", "tcp", "udp"],
}


def _turn_kind(url: str) -> str | None:
    """Classify a TURN url as ``udp`` / ``tcp`` / ``tls`` (None for STUN)."""
    u = url.lower()
    if u.startswith("turns:"):
        return "tls"
    if u.startswith("turn:"):
        return "tcp" if "transport=tcp" in u else "udp"
    return None


def _port_of(url: str) -> int:
    body = url.split("?", 1)[0]
    try:
        return int(body.rsplit(":", 1)[1])
    except (IndexError, ValueError):
        return 5349 if url.lower().startswith("turns:") else 3478


def servers_for_aiortc(servers: list[RTCIceServer]) -> list[RTCIceServer]:
    """Flatten + reorder ICE servers for aiortc's single-TURN limitation."""
    pref = os.environ.get("AVTR1_SERVER_TURN", "udp").strip().lower() or "udp"
    rank = _TRANSPORT_RANK.get(pref, _TRANSPORT_RANK["udp"])
    stun: list[RTCIceServer] = []
    turn: list[tuple[int, int, int, RTCIceServer]] = []
    order = 0
    for s in servers:
        urls = s.urls if isinstance(s.urls, list) else [s.urls]
        for url in urls:
            kind = _turn_kind(url)
            if kind is None:
                stun.append(RTCIceServer(urls=[url]))
                continue
            port = _port_of(url)
            # Within TLS / TCP, prefer 443 then 80: these pass almost any firewall.
            port_rank = {443: 0, 80: 1}.get(port, 2) if kind != "udp" else 0
            turn.append(
                (
                    rank.index(kind),
                    port_rank,
                    order,
                    RTCIceServer(urls=[url], username=s.username, credential=s.credential),
                )
            )
            order += 1
    turn.sort(key=lambda t: (t[0], t[1], t[2]))
    return stun + [t[3] for t in turn]


async def resolve_ice_servers() -> list[RTCIceServer]:
    servers: list[RTCIceServer] = []

    stun_url = os.environ.get("STUN_URL")
    if stun_url:
        servers.append(RTCIceServer(urls=[stun_url]))
    else:
        servers.append(
            RTCIceServer(
                urls=[
                    "stun:stun.l.google.com:19302",
                    "stun:stun.cloudflare.com:3478",
                ]
            )
        )

    turn_url = os.environ.get("TURN_URL")
    turn_user = os.environ.get("TURN_USERNAME")
    turn_cred = os.environ.get("TURN_CREDENTIAL")
    if turn_url and not (turn_user and turn_cred):
        # Browsers reject a turn: entry without both username and credential
        # (InvalidAccessError), which would break every call. Skip it.
        _LOGGER.warning(
            "ice: TURN_URL set but TURN_USERNAME/TURN_CREDENTIAL missing; TURN disabled"
        )
        turn_url = None
    if turn_url:
        servers.append(
            RTCIceServer(
                urls=[u.strip() for u in turn_url.split(",") if u.strip()],
                username=turn_user,
                credential=turn_cred,
            )
        )
        _LOGGER.info("ice: using manual TURN", url=turn_url)
        return servers

    kid = os.environ.get("CLOUDFLARE_TURN_KEY_ID")
    token = os.environ.get("CLOUDFLARE_TURN_KEY_TOKEN")
    if kid and token:
        try:
            servers.extend(await _fetch_cloudflare(kid, token))
            _LOGGER.info("ice: using Cloudflare TURN")
            return servers
        except Exception as e:
            _LOGGER.warning("ice: Cloudflare TURN fetch failed; STUN only", error=str(e))
    else:
        _LOGGER.warning(
            "ice: no TURN configured (set CLOUDFLARE_TURN_KEY_ID / CLOUDFLARE_TURN_KEY_TOKEN); "
            "video may fail to connect from a NAT-ed cloud notebook"
        )
    return servers
