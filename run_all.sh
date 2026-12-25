#!/bin/bash
# Full study on one CPU: 8-bit versions of Pyronear's deployed smoke detector, then every model on the
# Pyro-SDIS validation split. Each step is skipped when its output exists, so the script can be rerun after a stop.
set -e
cd "$(dirname "$0")"
PY=.venv/bin/python
FP32=ext/yolov11s_v8.3.0/best.onnx
TRAIN=ext/pyro-sdis/data
VAL=ext/pyro-sdis/data/val-00000-of-00001.parquet
OUT=results/detections.jsonl

q() {  # name, then quantize.py options
  local name=$1; shift
  [ -f "models/$name.onnx" ] || $PY smoke/quantize.py --model $FP32 --train $TRAIN --name "$name" "$@"
}
q int8_pc_mixed   --partners all      --per-channel
q int8_pc_force06 --partners force-06 --per-channel
q int8_pt_mixed   --partners all
q int8_all_mixed  --partners all      --per-channel --head int8

e() {  # name, model path
  $PY smoke/run_eval.py --model "$2" --name "$1" --val $VAL --out $OUT
}
e fp32 $FP32
e int8_pc_mixed models/int8_pc_mixed.onnx
e int8_pc_force06 models/int8_pc_force06.onnx
e int8_pt_mixed models/int8_pt_mixed.onnx
e int8_all_mixed models/int8_all_mixed.onnx
$PY smoke/run_eval.py --model models/fp32_prep_1024.onnx --name fp32_prep --val $VAL --out $OUT --limit 100
$PY smoke/analyze.py $OUT --out results/summary.json
touch results/all.done
