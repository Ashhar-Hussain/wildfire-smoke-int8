#!/bin/bash
# Two attempts to keep the 8-bit model's confidence: the head's class branch in 32 bits, and also the first convolution.
set -e
cd "$(dirname "$0")"
PY=.venv/bin/python
FP32=ext/yolov11s_v8.3.0/best.onnx
TRAIN=ext/pyro-sdis/data
VAL=ext/pyro-sdis/data/val-00000-of-00001.parquet
OUT=results/detections.jsonl
[ -f models/int8_pc_mixed_cls.onnx ] || $PY smoke/quantize.py --model $FP32 --train $TRAIN --name int8_pc_mixed_cls --partners all --per-channel --keep-float /model.23/cv3.
[ -f models/int8_pc_mixed_cls_stem.onnx ] || $PY smoke/quantize.py --model $FP32 --train $TRAIN --name int8_pc_mixed_cls_stem --partners all --per-channel --keep-float /model.23/cv3.,/model.0/
$PY smoke/run_eval.py --model models/int8_pc_mixed_cls.onnx --name int8_pc_mixed_cls --val $VAL --out $OUT
$PY smoke/run_eval.py --model models/int8_pc_mixed_cls_stem.onnx --name int8_pc_mixed_cls_stem --val $VAL --out $OUT
$PY smoke/analyze.py $OUT --out results/summary.json
$PY smoke/extra.py $OUT --out results/extra.json
touch results/fixes.done
