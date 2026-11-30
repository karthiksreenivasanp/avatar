"""Build the folder `kaggle kernels push` needs (used by .github/workflows/start-avatar.yml).

usage: python kaggle/make_push_dir.py OUT_DIR KERNEL_ID DATASET [IDLE_MINUTES]

Pushing a new version of the notebook makes Kaggle run it in the background
("Save & Run All") on GPU T4 x2 with internet and the model dataset attached.

Kaggle does not give API-started runs the notebook's attached Kaggle Secrets,
so the values listed in PASSED_SECRETS are read from this process's
environment (GitHub repository secrets) and written, base64-encoded, into the
pushed copy of cell 1. The notebook is private; the values never appear in
the GitHub log. Kaggle Secrets that are attached still take precedence.
"""

from __future__ import annotations

import base64
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
NB = "avtr1_kaggle_t4.ipynb"
PASSED_SECRETS = [
    "SARVAM_API_KEY",
    "TURN_URL",
    "TURN_USERNAME",
    "TURN_CREDENTIAL",
    "CLOUDFLARE_TURN_KEY_ID",
    "CLOUDFLARE_TURN_KEY_TOKEN",
    "NTFY_TOPIC",
]


def secrets_line() -> tuple[str, list[str]]:
    vals = {k: os.environ[k].strip() for k in PASSED_SECRETS if os.environ.get(k, "").strip()}
    if not vals:
        return "", []
    blob = base64.b64encode(json.dumps(vals).encode()).decode()
    line = (
        "import base64 as _b64, json as _js  # secrets passed from GitHub Actions\n"
        f'for _k, _v in _js.loads(_b64.b64decode("{blob}")).items(): os.environ.setdefault(_k, _v)\n'
    )
    return line, sorted(vals)


def main() -> None:
    out, kernel_id, dataset = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
    idle = sys.argv[4] if len(sys.argv) > 4 and sys.argv[4].strip() else "15"
    out.mkdir(parents=True, exist_ok=True)

    nb = json.loads((ROOT / NB).read_text())
    first_code = next(c for c in nb["cells"] if c["cell_type"] == "code")
    src = "".join(first_code["source"])
    if "import os\n" not in src:
        sys.exit("make_push_dir: 'import os' not found in the notebook's first code cell")
    passed, names = secrets_line()
    src = src.replace(
        "import os\n",
        f'import os\nos.environ["AVTR_IDLE_MINUTES"] = "{int(float(idle))}"  # set by GitHub Actions\n'
        + passed,
        1,
    )
    print("secrets passed from GitHub:", ", ".join(names) if names else "none", file=sys.stderr)
    first_code["source"] = src.splitlines(True)
    (out / NB).write_text(json.dumps(nb, indent=1, ensure_ascii=False))

    slug = kernel_id.split("/", 1)[1]
    meta = {
        "id": kernel_id,
        "title": slug,
        "code_file": NB,
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": True,
        "machine_shape": "NvidiaTeslaT4",
        "dataset_sources": [dataset],
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    }
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
