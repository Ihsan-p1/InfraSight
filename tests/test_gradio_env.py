"""Environment test: the Gradio interface stack installs beside the measuring stack.

Three things broke or nearly broke here before:
- gradio 6.33.1 needs huggingface_hub>=1.16 while transformers 4.57.3 (Depth Anything V2)
  needs huggingface_hub<1.0, so the pin is gradio 6.17.3, the newest that accepts both.
- pyarrow 26 refuses the venv's NumPy 1.26 on import (`pyarrow requires NumPy 2.0`).
- an unpinned install drifts: the version found here must be the one requirements-local.txt pins.

Run: python tests/test_gradio_env.py
"""
import importlib.metadata as md
import re
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
failures = []


def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name + (f": {detail}" if detail else ""))
    if not ok:
        failures.append(name)


pins = {name.lower().replace("-", "_"): version for name, version in
        re.findall(r"^([A-Za-z0-9_.-]+)==(\S+)", (ROOT / "requirements-local.txt").read_text(), re.M)}

import gradio  # noqa: E402

check("gradio matches the local pin", gradio.__version__ == pins.get("gradio"),
      f"installed {gradio.__version__}, pinned {pins.get('gradio')}")

import spaces  # noqa: E402,F401

check("spaces imports", True)

# transformers checks its huggingface_hub bound on import and raises when it is broken.
import transformers  # noqa: E402
from transformers import AutoModelForDepthEstimation  # noqa: E402,F401

check("transformers imports beside gradio", True,
      f"transformers {transformers.__version__}, huggingface_hub {md.version('huggingface_hub')}")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402

table = pa.Table.from_pandas(pd.DataFrame({"depth_mm": np.array([1.5, 6.2])}))
check("pandas and pyarrow work with the venv NumPy", table.num_rows == 2,
      f"numpy {np.__version__}, pyarrow {pa.__version__}")

for name in ("gradio", "numpy", "transformers", "huggingface_hub"):
    check(f"{name} pinned in requirements-local.txt", pins.get(name) == md.version(name),
          f"installed {md.version(name)}, pinned {pins.get(name)}")

sys.exit(1 if failures else 0)
