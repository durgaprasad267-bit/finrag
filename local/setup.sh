#!/bin/bash
# Run this ONCE, with internet: installs the Python packages and downloads the two search models.
set -e
cd "$(dirname "$0")/.."

PY=""
for name in python3.14 python3.13 python3.12 python3.11; do
  if command -v "$name" >/dev/null; then PY="$name"; break; fi
done
if [ -z "$PY" ]; then echo "❌ No Python 3.11 or newer found. Tell Claude."; exit 1; fi

echo "1 of 3: making a private Python for FinRAG with $PY"
"$PY" -m venv .venv
echo "2 of 3: installing packages (a few minutes)"
.venv/bin/python -m pip install -q --prefer-binary --disable-pip-version-check -r requirements.txt
echo "3 of 3: downloading the two search models (about 1.2 GB)"
HF_HUB_DISABLE_XET=1 .venv/bin/python - <<'PYTHON'
import shutil
from pathlib import Path
from huggingface_hub import snapshot_download
from sentence_transformers import CrossEncoder

FILES = ["*.json", "*.safetensors", "*.txt", "*.model", "1_Pooling/*"]
small, big = Path("models/bge-small-en-v1.5"), Path("models/bge-reranker-base")
if not (small / "model.safetensors").exists():
    snapshot_download("BAAI/bge-small-en-v1.5", local_dir=small, allow_patterns=FILES)
print("   ✅ embedding model")
if not big.exists():
    # store the re-ranker in 16 bits instead of 32, which halves its size
    full = Path("models/reranker-download")
    snapshot_download("BAAI/bge-reranker-base", local_dir=full, allow_patterns=FILES)
    CrossEncoder(str(full), max_length=512, model_kwargs={"dtype": "float16"}).save_pretrained(str(full) + "-16")
    Path(str(full) + "-16").rename(big)     # only now is it complete
    shutil.rmtree(full)
print("   ✅ re-ranker")
PYTHON
echo "✅ Setup finished"
