"""Build the folder `kaggle kernels push` needs (used by .github/workflows/start-avatar.yml).

usage: python kaggle/make_push_dir.py OUT_DIR KERNEL_ID DATASET [IDLE_MINUTES]

Pushing a new version of the notebook makes Kaggle run it in the background
("Save & Run All") on GPU T4 x2 with internet and the model dataset attached.
Secrets stay attached to the notebook on kaggle.com.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
NB = "avtr1_kaggle_t4.ipynb"


def main() -> None:
    out, kernel_id, dataset = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
    idle = sys.argv[4] if len(sys.argv) > 4 and sys.argv[4].strip() else "15"
    out.mkdir(parents=True, exist_ok=True)

    nb = json.loads((ROOT / NB).read_text())
    first_code = next(c for c in nb["cells"] if c["cell_type"] == "code")
    src = "".join(first_code["source"])
    src = src.replace(
        "import os\n",
        f'import os\nos.environ["AVTR_IDLE_MINUTES"] = "{int(float(idle))}"  # set by GitHub Actions\n',
        1,
    )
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
