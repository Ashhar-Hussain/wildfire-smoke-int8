"""Make 8-bit versions of Pyronear's smoke detector with ONNX Runtime post-training static quantization.

Calibration images come from the Pyro-SDIS training split only, never from the validation images used later.

  python smoke/quantize.py --model ext/yolov11s_v8.3.0/best.onnx --train ext/pyro-sdis/data \
      --name int8_pc_mixed --partners all --per-channel
"""

import argparse
import glob
import json
import os
import random
import sys
import time

import onnx
from onnxruntime.quantization import (CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType,
                                      quant_pre_process, quantize_static)
from onnxruntime.tools.onnx_model_utils import make_input_shape_fixed

sys.path.insert(0, os.path.dirname(__file__))
from data import iter_images, read_meta  # noqa: E402
from pyro_utils import prep_process  # noqa: E402


def pick_images(train_dir, partners, n, seed):
    """Choose n calibration images from the given partners, spread evenly over them."""
    rng = random.Random(seed)
    by_partner = {}
    for path in sorted(glob.glob(os.path.join(train_dir, "train-*.parquet"))):
        meta = read_meta(path)
        for name, partner in zip(meta.image_name, meta.partner):
            if partners == ["all"] or partner in partners:
                by_partner.setdefault(partner, []).append((path, name))
    for items in by_partner.values():
        rng.shuffle(items)
    chosen, keys = [], sorted(by_partner)
    while len(chosen) < n and any(by_partner[k] for k in keys):
        for k in keys:  # round robin, so small partners are not drowned out by large ones
            if by_partner[k] and len(chosen) < n:
                chosen.append(by_partner[k].pop())
    return chosen


class Reader(CalibrationDataReader):
    def __init__(self, chosen, imgsz):
        self.imgsz = imgsz
        self.files = {}
        for path, name in chosen:
            self.files.setdefault(path, set()).add(name)
        self.gen = self._gen()

    def _gen(self):
        for path, names in self.files.items():
            for _, rgb, _ in iter_images(path, names=names):
                x, _ = prep_process(rgb, self.imgsz)
                yield {"images": x}

    def get_next(self):
        return next(self.gen, None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--train", required=True, help="folder with the train-*.parquet files")
    ap.add_argument("--name", required=True)
    ap.add_argument("--partners", default="all", help="comma-separated partner ids, or all")
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--per-channel", action="store_true")
    ap.add_argument("--method", default="minmax", choices=["minmax", "percentile", "entropy"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--imgsz", type=int, default=1024)
    ap.add_argument("--head", default="float", choices=["float", "int8"],
                    help="float keeps the detection head's decoding (reshape, DFL, box maths, sigmoid, final "
                         "concat) in 32-bit; int8 quantizes every operation, as ONNX Runtime does by default")
    ap.add_argument("--keep-float", default="",
                    help="comma-separated node-name prefixes kept in 32-bit as well, e.g. /model.23/cv3. for the "
                         "class branch of the head or /model.0/ for the first convolution")
    ap.add_argument("--out", default="models")
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    # The deployed engine always feeds 1 x 3 x 1024 x 1024, so the input shape is fixed before quantizing.
    fixed = os.path.join(a.out, f"fp32_fixed_{a.imgsz}.onnx")
    prep = os.path.join(a.out, f"fp32_prep_{a.imgsz}.onnx")
    if not os.path.exists(prep):
        m = onnx.load(a.model)
        make_input_shape_fixed(m.graph, "images", [1, 3, a.imgsz, a.imgsz])
        onnx.save(m, fixed)
        quant_pre_process(fixed, prep, skip_symbolic_shape=False)
    chosen = pick_images(a.train, a.partners.split(","), a.n, a.seed)
    counts = {}
    for _, name in chosen:
        p = name.split("_")[0]
        counts[p] = counts.get(p, 0) + 1
    print("calibration images:", len(chosen), counts, flush=True)

    exclude = []
    if a.head == "float":
        for node in onnx.load(prep).graph.node:
            if node.name.startswith("/model.23/") and not node.name.startswith(("/model.23/cv2.", "/model.23/cv3.")):
                exclude.append(node.name)
    prefixes = tuple(p for p in a.keep_float.split(",") if p)
    if prefixes:
        exclude += [n.name for n in onnx.load(prep).graph.node if n.name.startswith(prefixes) and n.name not in exclude]
    print("operations kept in float:", len(exclude), flush=True)
    method = {"minmax": CalibrationMethod.MinMax, "percentile": CalibrationMethod.Percentile,
              "entropy": CalibrationMethod.Entropy}[a.method]
    t = time.time()
    out = os.path.join(a.out, f"{a.name}.onnx")
    quantize_static(prep, out, Reader(chosen, a.imgsz), quant_format=QuantFormat.QDQ, per_channel=a.per_channel,
                    activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8, calibrate_method=method,
                    nodes_to_exclude=exclude)
    # No CalibMaxIntermediateOutputs: in ONNX Runtime 1.32 it discards the collected ranges instead of merging
    # them. The min-max calibrator only keeps two small reductions per tensor and image, so memory stays low.
    info = {"name": a.name, "imgsz": a.imgsz, "partners": a.partners, "n": len(chosen), "per_partner": counts,
            "per_channel": a.per_channel, "head": a.head, "keep_float": a.keep_float, "kept_float": len(exclude), "method": a.method,
            "seed": a.seed, "seconds": round(time.time() - t), "bytes": os.path.getsize(out)}
    with open(os.path.join(a.out, f"{a.name}.json"), "w") as f:
        json.dump(info, f, indent=1)
    print(info, flush=True)


if __name__ == "__main__":
    main()
