# Live AI avatar (AVTR-1): Kaggle T4 backend + GitHub Pages frontend

```
 Browser (GitHub Pages page)
   |  HTTPS: start call, captions        -> Cloudflare quick tunnel (or localhost.run) -> Kaggle notebook (T4 GPU)
   |  WebRTC: avatar video + your voice  -> Cloudflare TURN relay   ->   renderer (TensorRT) + streamer
```

* **GitHub Pages** hosts only the web page (`docs/index.html`). It cannot run Python or a GPU.
* **Kaggle** runs the GPU part. Each session prints a new `https://….trycloudflare.com` link, and the page connects to it.
* **Hugging Face is not needed.** All model weights, the 19 avatars, the backgrounds and TensorRT engines already built for a T4 are in your backup. They go to Kaggle as a private **dataset**.

---

## 1. Accounts and keys (one time)

| What | Where | Used for |
|---|---|---|
| Kaggle account, **phone-verified** | kaggle.com → Settings → Phone verification | GPU + internet in notebooks |
| Sarvam API key | dashboard.sarvam.ai | speech-to-text, LLM and voice (the engine the page uses) |
| **ExpressTURN** account (free 1 TB/month, no card) | expressturn.com/signup → dashboard shows TURN server, Username, Password | relays the WebRTC video out of Kaggle (Kaggle accepts no incoming connections) |

Cloudflare TURN also works (secrets `CLOUDFLARE_TURN_KEY_ID` + `CLOUDFLARE_TURN_KEY_TOKEN`) instead of ExpressTURN.

> The old page had a Sarvam key written into the HTML. It has been removed from this repo. **Rotate that key** in the Sarvam dashboard, because the old file was served publicly.

## 2. Put this folder on GitHub

From a terminal inside this folder:

```bash
git init -b main
git add .
git commit -m "AVTR-1 live avatar: Kaggle T4 + GitHub Pages"
git remote add origin https://github.com/karthiksreenivasanp/avatar.git
git push -u origin main
```

Then turn on Pages: repo **Settings → Pages → Build and deployment → Source: Deploy from a branch → Branch `main`, folder `/docs` → Save**. After about a minute the page is at
`https://www.karthiksreenivasanp.social/avatar/`.

Never commit `artifacts/`, `.env`, `*.pem` or `turnserver.conf`. `.gitignore` already blocks them.

## 3. Upload the models to Kaggle (one time, about 3.8 GB)

1. kaggle.com → **Datasets → New Dataset**.
2. Drop in **`avtr1-artifacts.zip`** (it sits next to this folder in your backup). Kaggle unzips it automatically.
3. Title: `avtr1-artifacts`, visibility **Private** → **Create**. Wait until processing finishes.

## 4. Create the Kaggle notebook (one time)

1. kaggle.com → **Code → New Notebook → File → Import Notebook** → upload `kaggle/avtr1_kaggle_t4.ipynb`.
2. Right-hand panel → **Session options**: Accelerator **GPU T4 x2**, Internet **On**.
3. **Add Input → Your Datasets → avtr1-artifacts**.
4. **Add-ons → Secrets → Add**, using these exact names, and tick **Attach** for each:

   | Secret name | Value |
   |---|---|
   | `SARVAM_API_KEY` | your Sarvam key |
   | `TURN_URL` | `turn:free.expressturn.com:3478?transport=udp,turn:free.expressturn.com:3478?transport=tcp` |
   | `TURN_USERNAME` | `turn_username` from the ExpressTURN dashboard |
   | `TURN_CREDENTIAL` | `turn_password` from the ExpressTURN dashboard |

   Use the server shown under **TURN Servers** in the ExpressTURN dashboard (free plan: `free.expressturn.com:3478`).
5. In the first cell, check that `REPO_URL` is your repo.

## 5. Run it (every time)

**Run All**. Cell 6 prints:

```
 LIVE AVATAR IS RUNNING
   Open (GitHub Pages): https://www.karthiksreenivasanp.social/avatar/?backend=https://xxxx.trycloudflare.com
   Direct link:         https://xxxx.trycloudflare.com/
```

Open the first link, allow the microphone, pick an avatar and press the green call button. The page remembers the last backend. You can also paste a new tunnel URL into the bar at the top of the page.

| First run in a session | Time |
|---|---|
| Install environments (torch, TensorRT, aiortc) | ~8-12 min |
| Engine check (engines in the dataset were built on a T4, so they normally load as they are) | ~1 min; ~15-25 min only if they must be rebuilt |
| Benchmark | ~2 min |
| Load engines + all avatars | ~2-4 min |

## One-button Start / Stop (no need to open Kaggle)

**Start:** GitHub → **Actions** → **Start avatar (Kaggle GPU)** → **Run workflow**. The **Start** button on the web page opens that same page. GitHub pushes the notebook to Kaggle, which runs it in the background on GPU T4 x2. It's ready in about 5–10 minutes.

**Link:** the run posts its link to a private [ntfy.sh](https://ntfy.sh) channel. Open your bookmark
`https://www.karthiksreenivasanp.social/avatar/#t=<your NTFY_TOPIC>` once and the page finds the current link by itself from then on. If you subscribe to the same topic in the ntfy phone app, you also get an "Avatar is live" notification.

**Stop:** the red **Stop** button on the web page ends the Kaggle run and frees the GPU. The run also stops by itself after **15 minutes with no call** (change `idle_minutes` when you press Run workflow; 0 = never) or after 12 hours.

One-time setup:

| Where | Name | Value |
|---|---|---|
| GitHub repo → Settings → Secrets and variables → Actions → **New repository secret** | `KAGGLE_API_TOKEN` | a token from kaggle.com → Settings → API Tokens → Generate New Token |
| same place | `SARVAM_API_KEY`, `TURN_URL`, `TURN_USERNAME`, `TURN_CREDENTIAL` | the same values as the Kaggle Secrets |
| same place | `NTFY_TOPIC` | a long random name only you know, e.g. `avtr-` followed by 20 random letters/digits |

Kaggle does not give runs started from GitHub the notebook's Kaggle Secrets, so GitHub passes these values into the pushed copy of the notebook. The notebook is private and the values never appear in the GitHub log. Keep the notebook private: anyone who can open it can read them.

Anyone who knows the topic name can find the link, start calls with your Sarvam credit, or press Stop, so keep it private.

## Smoothness on a T4

A chunk is 5 frames (200 ms of video). The original server tuning decoded **2 of 5** frames through the neural face decoder and repeated them, so the face updated only about 10 times per second. That setting is now `AVTR1_KEYFRAMES` (1-5):

* The **benchmark cell** times 5, 4, 3, 2 and 1 on the T4 you were given. It keeps the largest value whose 90th-percentile chunk time is ≤ 160 ms, which leaves headroom for video encoding and transfer.
* The video always plays at 25 fps. The value sets how many different face images per second you get: 5 → 25/s (smoothest), 3 → 15/s, 2 → 10/s.
* To force a value, run `os.environ["AVTR1_KEYFRAMES"]="3"` before cells 4 and 6. Results are saved to `/kaggle/working/avtr_benchmark.json`.
* One GPU serves **one** live call at a time (`AVTR1_MAX_SESSIONS=1`). A second call gets "busy" instead of making both calls stutter.

## Limits

* Kaggle GPU sessions stop after 12 hours at most, and GPU time is limited each week (usually about 30 h; your account page shows the exact figure). An interactive session also counts toward the quota while it is open.
* The `trycloudflare.com` link changes every session.
* Anyone who has the tunnel link can start a call and use your Sarvam credit, and can read the TURN username and password from the page. Share the link only with people you trust. Re-open the new link printed by cell 6.
* Kaggle's Acceptable Use Policy forbids activity unrelated to ML/data science. Use this as a personal demo, not as an always-on public service.
* Licences: the renderer and streamer are **PolyForm Noncommercial**, and the InsightFace models are non-commercial research only. See `avtr-1/LICENSE.md`.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `Model dataset not found` | Add the dataset to the notebook (Add Input). It must contain `build_artifacts/`, `avatars_artifacts/`, `renderer_runtime_artifacts/`. |
| `pixi install failed` / no downloads | Settings → Internet **On** (phone verification required). |
| `No GPU` | Accelerator → **GPU T4 x2**, then restart the session. |
| Page shows "Backend offline" | The Kaggle session stopped or the link changed. Run cell 6 again and open the new link. |
| Call connects, no video (black) | TURN is missing or wrong. Check `TURN_URL` / `TURN_USERNAME` / `TURN_CREDENTIAL` (or the two `CLOUDFLARE_TURN_*` secrets). Cell 1 prints `Video relay: OK` when they're attached. |
| "Sarvam API key missing" | Add the `SARVAM_API_KEY` secret, tick Attach, then re-run cells 1 and 6. |
| Video stutters | Re-run cell 4 (benchmark) or force a lower `AVTR1_KEYFRAMES`. Close other tabs that are using the call. |
| Kaggle log: `quick tunnel provisioning failed with status 429` | Cloudflare is briefly refusing new links from that Kaggle machine. The run retries by itself and falls back to localhost.run (`https://….lhr.life`). Keep-alive keeps trying every minute; the page connects as soon as a link opens. |
| Logs | `/kaggle/working/avtr_logs/stack.log` (renderer + streamer), `tunnel-cloudflare.log`, `tunnel-localhost.run.log`. Cell 7 prints status every 5 minutes. |

## Repository layout

```
docs/index.html          GitHub Pages UI (copy of avtr-1/src/avaturn_live_streamer/local_stream_ui.html)
kaggle/avtr1_kaggle_t4.ipynb   notebook to import into Kaggle
kaggle/avtr_kaggle.py    setup / engines / benchmark / serve / status / stop
kaggle/check_engines.py  TensorRT engine compatibility check
kaggle/make_push_dir.py  builds the folder the Start workflow pushes to Kaggle
.github/workflows/start-avatar.yml  the one-button Start
kaggle/benchmark.py      picks AVTR1_KEYFRAMES for the GPU
avtr-1/                  AVTR-1 renderer + live streamer (your backup, secrets removed)
```

If you edit the UI, copy `avtr-1/src/avaturn_live_streamer/local_stream_ui.html` to `docs/index.html` again.
