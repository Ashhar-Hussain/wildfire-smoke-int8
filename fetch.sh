#!/bin/bash
# Download the deployed model (pyronear/yolov11s, tag v8.3.0) and Pyro-SDIS v2.0 from the Hugging Face Hub.
set -e
cd "$(dirname "$0")"
PY=${PY:-.venv/bin/python}
$PY - <<'PY'
from huggingface_hub import hf_hub_download
for f in ["onnx_cpu.tar.gz", "README.md", "manifest.yaml"]:
    hf_hub_download("pyronear/yolov11s", f, revision="v8.3.0", local_dir="ext/yolov11s_v8.3.0")
for f in ["README.md", "data/val-00000-of-00001.parquet"] + [f"data/train-0000{i}-of-00003.parquet" for i in range(3)]:
    hf_hub_download("pyronear/pyro-sdis", f, repo_type="dataset", local_dir="ext/pyro-sdis")
PY
tar -xzf ext/yolov11s_v8.3.0/onnx_cpu.tar.gz -C ext/yolov11s_v8.3.0
