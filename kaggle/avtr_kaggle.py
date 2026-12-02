#!/usr/bin/env python3
"""One-command runner for the AVTR-1 live avatar on a Kaggle GPU (T4).

Standard-library only, so it runs with Kaggle's own python before any
environment exists. Usage (from a notebook cell)::

    !python /tmp/avtr/avatar/kaggle/avtr_kaggle.py all

Sub-commands (each is idempotent, re-run safe):

    setup      GPU check, link the model dataset, install pixi envs, cloudflared
    engines    verify TensorRT engines on this GPU, rebuild only what fails
    benchmark  measure the GPU and pick AVTR1_KEYFRAMES (smoothness setting)
    serve      start renderer + streamer, open a Cloudflare tunnel, print URLs
    status     health + last log lines
    stop       stop everything started by `serve`
    all        setup -> engines -> benchmark -> serve

Secrets are read from env vars or, on Kaggle, from Add-ons -> Secrets:
    SARVAM_API_KEY                         (required: voice engine)
    TURN_URL, TURN_USERNAME, TURN_CREDENTIAL   (video relay, e.g. ExpressTURN free tier)
      or CLOUDFLARE_TURN_KEY_ID + CLOUDFLARE_TURN_KEY_TOKEN
Optional: AVTR1_KEYFRAMES (skip auto-benchmark), PAGES_URL, AVTR_DATASET_DIR.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import signal
import socket
import struct
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PROJ = REPO / "avtr-1"
WORK = Path(os.environ.get("AVTR_WORK", "/tmp/avtr"))
STORAGE = WORK / "storage"  # AVTR1_LOCAL_STORAGE
MAIN = STORAGE / "main"
OUT = Path("/kaggle/working") if Path("/kaggle/working").is_dir() else WORK / "out"
LOGS = OUT / "avtr_logs"
STATE_FILE = WORK / "state.json"
PIXI = Path.home() / ".pixi" / "bin" / "pixi"
CLOUDFLARED = WORK / "bin" / "cloudflared"
PY_RENDER = PROJ / ".pixi" / "envs" / "default" / "bin" / "python"
PY_STREAM = PROJ / ".pixi" / "envs" / "streamer" / "bin" / "python"
STOP_FLAG = WORK / "STOP"  # written by the web page's Stop button (POST /shutdown)
STREAMER_PORT = 7860
RENDERER_PORT = 8000

SECRET_NAMES = [
    "SARVAM_API_KEY",
    "CLOUDFLARE_TURN_KEY_ID",
    "CLOUDFLARE_TURN_KEY_TOKEN",
    "TURN_URL",
    "TURN_USERNAME",
    "TURN_CREDENTIAL",
    "OPENAI_API_KEY",
    "NTFY_TOPIC",
]


# --------------------------------------------------------------------------- utils
def log(msg: str) -> None:
    print(f"[avtr] {msg}", flush=True)


def die(msg: str) -> None:
    print(f"\n[avtr] ERROR: {msg}\n", flush=True)
    sys.exit(1)


def run(cmd: list[str] | str, *, env: dict | None = None, cwd: Path | None = None, check: bool = True) -> int:
    shown = cmd if isinstance(cmd, str) else " ".join(str(c) for c in cmd)
    log(f"$ {shown}")
    rc = subprocess.call(cmd, env=env, cwd=cwd, shell=isinstance(cmd, str))
    if check and rc != 0:
        die(f"command failed (exit {rc}): {shown}")
    return rc


def load_state() -> dict:
    try:
        return json.loads(STATE_FILE.read_text())
    except Exception:
        return {}


def save_state(**kw) -> None:
    st = load_state()
    st.update(kw)
    WORK.mkdir(parents=True, exist_ok=True)
    STATE_FILE.write_text(json.dumps(st, indent=2))


def load_secrets() -> None:
    """Copy Kaggle Secrets into os.environ.

    Fresh values from Kaggle win over values inherited from the notebook
    kernel, so a secret edited after cell 1 ran is picked up on `serve`.
    """
    try:
        from kaggle_secrets import UserSecretsClient  # type: ignore

        client = UserSecretsClient()
    except Exception:
        return
    for name in SECRET_NAMES:
        try:
            val = client.get_secret(name)
        except Exception:
            continue
        if val:
            os.environ[name] = val.strip()


def http_get(url: str, timeout: float = 5.0) -> tuple[int, str]:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return r.status, r.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        return e.code, ""
    except Exception:
        return 0, ""


def notify(message: str, *, title: str | None = None, click: str | None = None) -> None:
    """Publish to the private ntfy.sh topic (NTFY_TOPIC secret), if set.

    The GitHub Pages site polls this topic to find the current backend link,
    and the ntfy phone app (subscribed to the topic) shows a notification.
    """
    topic = os.environ.get("NTFY_TOPIC", "").strip()
    if not topic:
        return
    headers = {"Content-Type": "text/plain"}
    if title:
        headers["Title"] = title
    if click:
        headers["Click"] = click
    req = urllib.request.Request(
        f"https://ntfy.sh/{topic}", data=message.encode(), headers=headers, method="POST"
    )
    try:
        urllib.request.urlopen(req, timeout=10).read()
        log(f"published to ntfy topic ({title or message[:40]})")
    except Exception as e:  # noqa: BLE001
        log(f"ntfy publish failed: {e}")


def tail(path: Path, n: int = 25) -> str:
    try:
        return "\n".join(path.read_text(errors="replace").splitlines()[-n:])
    except Exception:
        return "(no log yet)"


# --------------------------------------------------------------------------- setup
def gpu_check() -> None:
    if not shutil.which("nvidia-smi"):
        die("No GPU. Notebook -> Settings -> Accelerator -> 'GPU T4 x2', then restart the session.")
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
        capture_output=True, text=True,
    ).stdout.strip()
    log(f"GPU(s): {out.replace(chr(10), ' | ')}")
    if "T4" not in out:
        log("NOTE: engines in the dataset were built on a T4 (sm75); on another GPU they will be rebuilt.")


def find_dataset() -> Path:
    """Locate the uploaded model folder (the one holding build_artifacts/ etc.)."""
    hint = os.environ.get("AVTR_DATASET_DIR")
    roots = [Path(hint)] if hint else [Path("/kaggle/input")]
    for root in roots:
        if not root.exists():
            continue
        for dirpath, dirnames, _ in os.walk(root, followlinks=True):
            depth = len(Path(dirpath).relative_to(root).parts)
            if {"build_artifacts", "avatars_artifacts", "renderer_runtime_artifacts"} <= set(dirnames):
                return Path(dirpath)
            if depth >= 6:
                dirnames[:] = []
    die(
        "Model dataset not found. In the notebook: Add Input -> Your Datasets -> the dataset made "
        "from avtr1-artifacts.zip (it must contain build_artifacts/, avatars_artifacts/, "
        "renderer_runtime_artifacts/)."
    )
    raise SystemExit  # unreachable


def link_storage(ds: Path) -> None:
    """Read-only model dirs are symlinked; engines + root files are copied (writable)."""
    MAIN.mkdir(parents=True, exist_ok=True)
    for entry in sorted(ds.iterdir()):
        dst = MAIN / entry.name
        if dst.exists() or dst.is_symlink():
            continue
        if entry.is_dir() and entry.name.endswith("_cc"):
            shutil.copytree(entry, dst)  # TensorRT engines: may be rebuilt in place
        elif entry.is_dir():
            dst.symlink_to(entry, target_is_directory=True)
        else:
            shutil.copy2(entry, dst)
    log(f"Model files ready in {MAIN} (from {ds})")
    refs = sorted(p.stem for p in (MAIN / "avatars_artifacts" / "reference_frames").glob("*.png"))
    log(f"Avatars: {', '.join(refs)}")


def install_pixi() -> None:
    if PIXI.exists():
        return
    env = dict(os.environ, PIXI_NO_PATH_UPDATE="1")
    if os.environ.get("PIXI_VERSION"):
        env["PIXI_VERSION"] = os.environ["PIXI_VERSION"]
    run("curl -fsSL https://pixi.sh/install.sh | bash", env=env)
    if not PIXI.exists():
        die("pixi install failed. Is Internet ON? (Notebook -> Settings -> Internet; needs a phone-verified account)")


def pixi_env(name: str, py: Path) -> None:
    if py.exists():
        log(f"pixi env '{name}' already installed")
        return
    env = dict(os.environ)
    # Kaggle's driver may report an older CUDA than the lock file's 12.8; the
    # cu128 wheels still run on any R525+ driver (CUDA minor-version compat).
    env.setdefault("CONDA_OVERRIDE_CUDA", "12.8")
    t = time.time()
    run([str(PIXI), "install", "--manifest-path", str(PROJ / "pixi.toml"), "-e", name, "--frozen"], env=env, cwd=PROJ)
    log(f"pixi env '{name}' installed in {time.time() - t:.0f}s")


def install_cloudflared() -> None:
    if CLOUDFLARED.exists():
        return
    CLOUDFLARED.parent.mkdir(parents=True, exist_ok=True)
    url = "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64"
    run(["curl", "-fsSL", "-o", str(CLOUDFLARED), url])
    CLOUDFLARED.chmod(0o755)


def cmd_setup() -> None:
    load_secrets()
    notify("starting", title="Avatar starting on the Kaggle GPU")
    gpu_check()
    WORK.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    free_gb = shutil.disk_usage(WORK).free / 1e9
    log(f"Work dir {WORK}  free disk {free_gb:.0f} GB")
    if free_gb < 25:
        log("WARNING: < 25 GB free; the Python/CUDA environments need ~20 GB.")
    ds = find_dataset()
    link_storage(ds)
    install_pixi()
    pixi_env("default", PY_RENDER)  # renderer: torch + TensorRT + onnxruntime
    pixi_env("streamer", PY_STREAM)  # WebRTC streamer: aiortc + fastapi
    if shutil.disk_usage(WORK).free / 1e9 < 10:
        run([str(PIXI), "clean", "cache", "--yes"], check=False)
    install_cloudflared()
    log("setup done")


# --------------------------------------------------------------------------- engines
def render_env() -> dict:
    env = dict(os.environ)
    env["AVTR1_LOCAL_STORAGE"] = str(STORAGE)
    env["PYTHONPATH"] = str(PROJ / "src")
    return env


def cmd_engines() -> None:
    if not PY_RENDER.exists():
        die("run `setup` first")
    report = WORK / "engines.json"
    rc = run([str(PY_RENDER), str(REPO / "kaggle" / "check_engines.py"), str(report)],
             env=render_env(), cwd=PROJ, check=False)
    if rc == 2:
        die("No CUDA GPU visible to PyTorch.")
    if rc == 0:
        return
    groups = json.loads(report.read_text()).get("rebuild_groups", [])
    scripts = {
        "renderer": "scripts/build_renderer_engines.py",
        "avtr1": "scripts/build_avtr1_engines.py",
        "hubert": "scripts/build_hubert_engine.py",
    }
    log(f"Building TensorRT engines for this GPU: {groups} (one-time, ~10-25 min)")
    for g in groups:
        t = time.time()
        run([str(PY_RENDER), scripts[g]], env=render_env(), cwd=PROJ)
        log(f"{g} engines built in {(time.time() - t) / 60:.1f} min")
    if run([str(PY_RENDER), str(REPO / "kaggle" / "check_engines.py"), str(report)],
           env=render_env(), cwd=PROJ, check=False) != 0:
        die("engines still fail to load after rebuild; see output above")
    # Keep a copy so they can be saved as a new dataset version (skips rebuilding next time).
    keep = OUT / "rebuilt_engines"
    for sub in ("renderer_runtime_artifacts_cc", "speech2motion_runtime_artifacts_cc"):
        shutil.copytree(MAIN / sub, keep / sub, dirs_exist_ok=True)
    shutil.copy2(MAIN / "avtr1_normalizer.safetensors", keep / "avtr1_normalizer.safetensors")
    log(f"Rebuilt engines copied to {keep} (optional: add them to your dataset to skip this next time)")


# --------------------------------------------------------------------------- benchmark
def cmd_benchmark() -> int:
    forced = os.environ.get("AVTR1_KEYFRAMES")
    if forced:
        log(f"AVTR1_KEYFRAMES={forced} set manually; skipping benchmark")
        save_state(keyframes=int(forced))
        return int(forced)
    out = WORK / "benchmark.json"
    run([str(PY_RENDER), str(REPO / "kaggle" / "benchmark.py"), str(out)], env=render_env(), cwd=PROJ)
    data = json.loads(out.read_text())
    shutil.copy2(out, OUT / "avtr_benchmark.json")
    save_state(keyframes=int(data["keyframes"]), benchmark=data)
    return int(data["keyframes"])


# --------------------------------------------------------------------------- networking
def stun_udp_ok(host: str, port: int, timeout: float = 2.0) -> bool:
    """True if this container can do UDP to the internet (STUN binding request)."""
    tid = os.urandom(12)
    req = struct.pack("!HHI", 0x0001, 0, 0x2112A442) + tid
    try:
        addr = socket.getaddrinfo(host, port, socket.AF_INET, socket.SOCK_DGRAM)[0][4]
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.settimeout(timeout)
            s.sendto(req, addr)
            data, _ = s.recvfrom(2048)
        return len(data) >= 20 and data[8:20] == tid
    except Exception:
        return False


def check_cloudflare_turn() -> bool:
    kid = os.environ.get("CLOUDFLARE_TURN_KEY_ID")
    tok = os.environ.get("CLOUDFLARE_TURN_KEY_TOKEN")
    if not (kid and tok):
        return False
    req = urllib.request.Request(
        f"https://rtc.live.cloudflare.com/v1/turn/keys/{kid}/credentials/generate",
        data=json.dumps({"ttl": 600}).encode(),
        headers={"Authorization": f"Bearer {tok}", "Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            ok = r.status in (200, 201) and "iceServers" in r.read().decode()
    except Exception as e:  # noqa: BLE001
        log(f"Cloudflare TURN check failed: {e}  (check the two CLOUDFLARE_TURN_* secrets)")
        return False
    log("Cloudflare TURN credentials OK")
    return ok


# --------------------------------------------------------------------------- serve
def pages_url() -> str | None:
    if os.environ.get("PAGES_URL"):
        return os.environ["PAGES_URL"].rstrip("/") + "/"
    try:
        origin = subprocess.run(["git", "-C", str(REPO), "remote", "get-url", "origin"],
                                capture_output=True, text=True).stdout.strip()
    except Exception:
        return None
    m = re.search(r"github\.com[:/]+([^/]+)/([^/]+?)(?:\.git)?/?$", origin)
    if not m:
        return None
    user, repo = m.group(1), m.group(2)
    if repo.lower() == f"{user.lower()}.github.io":
        url = f"https://{user}.github.io/"
    else:
        url = f"https://{user}.github.io/{repo}/"
    # A custom domain on the user's Pages site makes github.io redirect there,
    # often to plain http (no microphone). Follow it and force https.
    try:
        with urllib.request.urlopen(url, timeout=8) as r:
            final = r.geturl()
        if final:
            url = final
    except Exception:
        pass
    if url.startswith("http://"):
        url = "https://" + url[len("http://"):]
    return url if url.endswith("/") else url + "/"


def preload_list() -> str:
    if os.environ.get("PRELOAD_AVATARS"):
        return os.environ["PRELOAD_AVATARS"]
    refs = sorted(p.stem for p in (MAIN / "avatars_artifacts" / "reference_frames").glob("*.png"))
    return ",".join(refs)


def _kill(pid: int | None) -> None:
    if not pid:
        return
    try:
        os.killpg(pid, signal.SIGTERM)
    except Exception:
        try:
            os.kill(pid, signal.SIGTERM)
        except Exception:
            pass


def _pkill(patterns: list[str]) -> None:
    """Kill processes whose command line contains any pattern (never ourselves)."""
    me = {os.getpid(), os.getppid()}
    for proc in Path("/proc").iterdir():
        if not proc.name.isdigit() or int(proc.name) in me:
            continue
        try:
            cmdline = (proc / "cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")
        except Exception:
            continue
        if any(p in cmdline for p in patterns):
            try:
                os.kill(int(proc.name), signal.SIGTERM)
            except Exception:
                pass


def _renderer_ready(body: str) -> bool:
    try:
        return bool(json.loads(body).get("renderer"))
    except Exception:
        return False


def cmd_stop(publish: bool = True) -> None:
    st = load_state()
    for key in ("tunnel_pid", "stack_pid"):
        _kill(st.get(key))
    _pkill(["scripts/run_local_stream.py", "avtr1_renderer.api.app", "local_stream_cli", *TUNNEL_MARKERS])
    time.sleep(3)
    if publish:
        load_secrets()
        notify("stopped", title="Avatar stopped")
    save_state(tunnel_pid=None, stack_pid=None, public_url=None)
    log("stopped")


# --------------------------------------------------------------------------- public link
# The browser reaches the backend over HTTPS through a free, account-less tunnel.
# Cloudflare quick tunnels come first; they sometimes refuse new tunnels from busy
# Kaggle IPs ("status 429"), so attempts are retried and alternate with
# localhost.run (plain ssh, no account). Media never goes through the tunnel.
CF_URL_RE = r"https://[a-z0-9-]+\.trycloudflare\.com"
LHR_URL_RE = r"https://[a-z0-9-]+\.lhr\.life"
TUNNEL_MARKERS = ["cloudflared tunnel", "nokey@localhost.run"]


def _alive(pid: int | None) -> bool:
    """True if the process exists and is not a zombie."""
    if not pid:
        return False
    try:
        stat = Path(f"/proc/{int(pid)}/stat").read_text()
        return stat.rsplit(")", 1)[1].split()[0] != "Z"
    except Exception:
        return False


def _ssh_bin() -> str | None:
    ssh = shutil.which("ssh")
    if ssh:
        return ssh
    log("installing ssh client for the backup tunnel ...")
    subprocess.call("apt-get install -y -qq openssh-client >/dev/null 2>&1 || "
                    "(apt-get update -qq >/dev/null 2>&1 && apt-get install -y -qq openssh-client >/dev/null 2>&1)",
                    shell=True, timeout=240)
    return shutil.which("ssh")


def _launch_tunnel(kind: str) -> tuple[int | None, str | None]:
    LOGS.mkdir(parents=True, exist_ok=True)
    tun_log = LOGS / f"tunnel-{kind}.log"
    target = f"127.0.0.1:{STREAMER_PORT}"
    if kind == "cloudflare":
        if not CLOUDFLARED.exists():
            install_cloudflared()
        cmd: list[str] | str = [str(CLOUDFLARED), "tunnel", "--no-autoupdate", "--url", f"http://{target}"]
        pattern = CF_URL_RE
    else:
        ssh = _ssh_bin()
        if not ssh:
            log("backup tunnel unavailable (no ssh client)")
            return None, None
        # `sleep infinity |` keeps ssh's stdin open after this process exits.
        cmd = (f"sleep infinity | {ssh} -T -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null "
               f"-o ServerAliveInterval=30 -o ServerAliveCountMax=3 -o ExitOnForwardFailure=yes "
               f"-R 80:{target} nokey@localhost.run")
        pattern = LHR_URL_RE
    with open(tun_log, "wb") as fh:
        proc = subprocess.Popen(cmd, shell=isinstance(cmd, str), stdout=fh, stderr=subprocess.STDOUT,
                                stdin=subprocess.DEVNULL, start_new_session=True)
    for _ in range(45):
        text = tun_log.read_text(errors="replace")
        found = [u for u in re.findall(pattern, text) if not u.startswith(("https://api.", "https://admin."))]
        if found:
            return proc.pid, found[-1]
        if proc.poll() is not None:
            break
        time.sleep(1)
    reason = [ln for ln in tail(tun_log, 30).splitlines() if re.search(r"(?i)fail|error|denied|refused|429", ln)]
    log(f"{kind} tunnel failed: {(reason[-1] if reason else 'no link printed')[:200]}")
    _kill(proc.pid)
    return None, None


def close_tunnel() -> None:
    _kill(load_state().get("tunnel_pid"))
    _pkill(TUNNEL_MARKERS)
    save_state(tunnel_pid=None)


def open_tunnel(budget: float = 300) -> str | None:
    """Open a public HTTPS link to the streamer, publish it, return it (None if all attempts fail)."""
    close_tunnel()
    order = ["cloudflare", "cloudflare", "localhost.run"]
    t0, attempt = time.time(), 0
    while True:
        kind = order[attempt % len(order)]
        attempt += 1
        pid, url = _launch_tunnel(kind)
        if url:
            for _ in range(45):  # wait until the public hostname resolves and answers
                if http_get(url + "/healthz", 5)[0] == 200:
                    break
                time.sleep(2)
            else:
                log(f"{kind} link {url} does not answer; trying again")
                _kill(pid)
                url = None
        if url:
            save_state(tunnel_pid=pid, public_url=url)
            log(f"public link ({kind}): {url}")
            pages = pages_url()
            notify(url, title="Avatar is live", click=f"{pages}?backend={url}" if pages else url)
            return url
        if time.time() - t0 + 20 > budget:
            save_state(public_url=None)
            return None
        time.sleep(min(10 * attempt, 30))


def cmd_serve() -> None:
    if not PY_STREAM.exists():
        die("run `setup` first")
    load_secrets()
    st = load_state()
    keyframes = os.environ.get("AVTR1_KEYFRAMES") or str(st.get("keyframes") or 2)

    if not os.environ.get("SARVAM_API_KEY"):
        log("WARNING: SARVAM_API_KEY secret not set -> calls will fail with 'Sarvam API key missing'.")
    manual = [n for n in ("TURN_URL", "TURN_USERNAME", "TURN_CREDENTIAL") if os.environ.get(n)]
    if manual and len(manual) < 3:
        missing = sorted({"TURN_URL", "TURN_USERNAME", "TURN_CREDENTIAL"} - set(manual))
        log(f"WARNING: TURN secret(s) empty or not attached: {', '.join(missing)} -> TURN disabled")
    turn_ok = len(manual) == 3 or check_cloudflare_turn()
    if not turn_ok:
        log("WARNING: no working TURN relay. Video usually cannot reach your browser from Kaggle "
            "without one. Add TURN_URL / TURN_USERNAME / TURN_CREDENTIAL (expressturn.com, free) "
            "or CLOUDFLARE_TURN_KEY_ID / CLOUDFLARE_TURN_KEY_TOKEN secrets.")
    udp = stun_udp_ok("stun.cloudflare.com", 3478) or stun_udp_ok("stun.l.google.com", 19302)
    server_turn = os.environ.get("AVTR1_SERVER_TURN") or ("udp" if udp else "tls")
    log(f"Outbound UDP from Kaggle: {'yes' if udp else 'blocked'} -> server relays via TURN/{server_turn}")

    cmd_stop(publish=False)
    STOP_FLAG.unlink(missing_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env.update(
        AVTR1_LOCAL_STORAGE=str(STORAGE),
        STREAMER_HOST="127.0.0.1",
        STREAMER_PORT=str(STREAMER_PORT),
        RENDERER_PORT=str(RENDERER_PORT),
        AVTR1_KEYFRAMES=str(keyframes),
        AVTR1_MAX_SESSIONS=os.environ.get("AVTR1_MAX_SESSIONS", "1"),
        AVTR1_SERVER_TURN=server_turn,
        PRELOAD_AVATARS=preload_list(),
        RENDERER_HEALTH_TIMEOUT="1200",
        AVTR_STOP_FLAG=str(STOP_FLAG),
        PYTHONUNBUFFERED="1",
    )
    stack_log = LOGS / "stack.log"
    log(f"Starting renderer + streamer (AVTR1_KEYFRAMES={keyframes}); log: {stack_log}")
    with open(stack_log, "ab") as fh:
        stack = subprocess.Popen(
            [str(PY_STREAM), "scripts/run_local_stream.py"],
            cwd=PROJ, env=env, stdout=fh, stderr=subprocess.STDOUT, start_new_session=True,
        )
    save_state(stack_pid=stack.pid)

    t0 = time.time()
    last_print = 0.0
    while True:
        code, body = http_get(f"http://127.0.0.1:{STREAMER_PORT}/healthz", 3)
        if code == 200 and _renderer_ready(body):
            break
        if stack.poll() is not None:
            print(tail(stack_log, 60))
            die("renderer/streamer exited during start-up (log above)")
        if time.time() - t0 > 1500:
            print(tail(stack_log, 60))
            die("start-up timed out after 25 min")
        if time.time() - last_print > 30:
            r_code, _ = http_get(f"http://127.0.0.1:{RENDERER_PORT}/health", 3)
            phase = "streamer starting" if r_code == 200 else "loading GPU engines + avatars"
            log(f"... {phase} ({time.time() - t0:.0f}s)")
            last_print = time.time()
        time.sleep(3)
    log(f"Backend healthy after {time.time() - t0:.0f}s")

    url = open_tunnel(budget=300)
    if not url:
        log("WARNING: no public link yet (tunnel services busy). Keep-alive keeps retrying every "
            "minute and the web page connects as soon as one opens.")
        return
    pages = pages_url()
    lines = [
        "",
        "=" * 72,
        " LIVE AVATAR IS RUNNING",
        f"   Open (GitHub Pages): {pages}?backend={url}" if pages else "",
        f"   Direct link:         {url}/",
        f"   Smoothness:          AVTR1_KEYFRAMES={keyframes} (5 = every frame decoded)",
        "   Allow the microphone, pick an avatar, press the green call button.",
        "   Keep this Kaggle tab open; stopping the session ends the link.",
        "=" * 72,
    ]
    text = "\n".join(line for line in lines if line != "")
    print(text, flush=True)
    (OUT / "avtr_urls.txt").write_text(text + "\n")


def cmd_status() -> None:
    st = load_state()
    code, body = http_get(f"http://127.0.0.1:{STREAMER_PORT}/healthz", 3)
    log(f"backend: {'up ' + body if code == 200 else 'DOWN'}   public url: {st.get('public_url')}")
    try:
        gpu = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used,temperature.gpu,clocks.sm",
             "--format=csv,noheader"], capture_output=True, text=True, timeout=20,
        ).stdout.strip()
    except Exception as e:  # noqa: BLE001
        gpu = f"n/a ({e.__class__.__name__})"
    log(f"gpu: {gpu}")
    print(tail(LOGS / "stack.log", 15))


def cmd_secrets() -> None:
    """Show which Kaggle secrets load (length only, never the value)."""
    try:
        from kaggle_secrets import UserSecretsClient  # type: ignore

        client = UserSecretsClient()
    except Exception as e:  # noqa: BLE001
        die(f"Kaggle secrets client unavailable: {e}")
    for name in SECRET_NAMES:
        try:
            val = client.get_secret(name) or ""
        except Exception as e:  # noqa: BLE001
            print(f"  {name:28s} NOT LOADED  ({type(e).__name__}: {str(e)[:160]})")
            continue
        extra = ""
        if name == "TURN_URL":
            extra = "  servers: " + ", ".join(u.split("?")[0] for u in val.split(",") if u.strip())
        state = "ok" if val.strip() else "EMPTY"
        print(f"  {name:28s} {state:6s} length {len(val.strip())}{extra}")


def _health() -> dict | None:
    code, body = http_get(f"http://127.0.0.1:{STREAMER_PORT}/healthz", 5)
    if code != 200:
        return None
    try:
        return json.loads(body)
    except Exception:
        return None


def cmd_keepalive() -> None:
    """Keep the run alive until Stop is pressed, nobody calls for a while, or time runs out.

    Ends (so a background Kaggle run finishes and frees the GPU) when:
      * the web page's Stop button was pressed (STOP flag),
      * no call for AVTR_IDLE_MINUTES (default 15) -- 0 disables,
      * AVTR_KEEPALIVE_HOURS (default 11.5) have passed,
      * the backend has been down for ~3 minutes.
    """
    hours = float(os.environ.get("AVTR_KEEPALIVE_HOURS", "11.5"))
    idle_min = float(os.environ.get("AVTR_IDLE_MINUTES", "15"))
    end = time.time() + hours * 3600
    down_since: float | None = None
    last_status = 0.0
    last_link_check = 0.0
    link_fails = 0
    load_secrets()
    log(f"keep-alive: auto-stop after {idle_min:g} idle min (0 = never), max {hours:g} h")
    reason = f"time limit ({hours:g} h)"
    while time.time() < end:
        if STOP_FLAG.exists():
            reason = "Stop button pressed"
            break
        h = _health()
        if h is None:
            down_since = down_since or time.time()
            if time.time() - down_since > 180:
                reason = "backend down for 3 minutes"
                break
        else:
            down_since = None
            idle = float(h.get("idle_seconds") or 0)
            if idle_min > 0 and not h.get("active_calls") and idle > idle_min * 60:
                reason = f"no calls for {idle_min:g} minutes"
                break
            # Public link watchdog: reopen it if it never opened, its process died,
            # or it stopped answering for 3 checks in a row (about 3 minutes).
            if time.time() - last_link_check > 60:
                last_link_check = time.time()
                st = load_state()
                url = st.get("public_url")
                ok = bool(url) and _alive(st.get("tunnel_pid")) and http_get(url + "/healthz", 10)[0] == 200
                link_fails = 0 if ok else link_fails + 1
                if not url or link_fails >= 3:
                    log("public link down; opening a new one")
                    open_tunnel(budget=90)
                    link_fails = 0
                    last_link_check = time.time()
        if time.time() - last_status > 300:
            try:
                cmd_status()
            except Exception as e:  # noqa: BLE001 - never let status output end the run
                log(f"status failed: {e}")
            last_status = time.time()
        time.sleep(20)
    log(f"stopping: {reason}")
    STOP_FLAG.unlink(missing_ok=True)
    cmd_stop()


def main() -> None:
    cmds = {
        "setup": cmd_setup,
        "engines": cmd_engines,
        "benchmark": cmd_benchmark,
        "serve": cmd_serve,
        "status": cmd_status,
        "stop": cmd_stop,
        "keepalive": cmd_keepalive,
        "secrets": cmd_secrets,
    }
    arg = sys.argv[1] if len(sys.argv) > 1 else "all"
    load_secrets()
    if arg == "all":
        cmd_setup()
        cmd_engines()
        cmd_benchmark()
        cmd_serve()
        return
    if arg not in cmds:
        die(f"unknown command {arg!r}; choose from: all, {', '.join(cmds)}")
    cmds[arg]()


if __name__ == "__main__":
    main()
