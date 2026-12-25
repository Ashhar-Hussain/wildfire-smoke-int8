"""Run one ONNX smoke detector on the Pyro-SDIS validation split and save its detections, one line per image.

Detections are kept down to a confidence of 0.01 (the deployed engine keeps 0.05 and up), after Pyronear's own
suppression, so that every threshold can be studied later. A stopped run carries on where it left off.

  python smoke/run_eval.py --model models/int8_pc_mixed.onnx --name int8_pc_mixed \
      --val ext/pyro-sdis/data/val-00000-of-00001.parquet --out results/detections.jsonl
"""

import argparse
import json
import os
import sys
import time

import onnxruntime as ort

sys.path.insert(0, os.path.dirname(__file__))
from data import iter_images, read_meta  # noqa: E402
from pyro_utils import post_process, prep_process  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--conf", type=float, default=0.01)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0, help="stop once this many images are saved for this model")
    a = ap.parse_args()

    done = set()
    if os.path.exists(a.out):
        with open(a.out) as f:
            for line in f:
                r = json.loads(line)
                if r["model"] == a.name:
                    done.add(r["image_name"])
    todo = [name for name in read_meta(a.val).image_name if name not in done]
    if a.limit:
        todo = todo[:max(0, a.limit - len(done))]
    if not todo:
        print(f"{a.name}: nothing to do", flush=True)
        return
    so = ort.SessionOptions()
    so.intra_op_num_threads = a.threads
    so.inter_op_num_threads = 1
    so.log_severity_level = 3
    sess = ort.InferenceSession(a.model, so, providers=["CPUExecutionProvider"])
    inp, outp = sess.get_inputs()[0].name, sess.get_outputs()[0].name

    n, t0 = 0, time.time()
    with open(a.out, "a") as f:
        for meta, rgb, gt in iter_images(a.val, names=set(todo)):
            x, pad = prep_process(rgb)
            t = time.time()
            raw = sess.run([outp], {inp: x})[0][0]
            ms = (time.time() - t) * 1000
            det = post_process(raw, pad, a.conf)
            rec = dict(meta, model=a.name, ms=round(ms, 1), h=int(rgb.shape[0]), w=int(rgb.shape[1]),
                       gt=[[round(float(v), 5) for v in b] for b in gt],
                       det=[[round(float(v), 5) for v in d] for d in det])
            f.write(json.dumps(rec) + "\n")
            f.flush()
            n += 1
            if n % 50 == 0:
                print(f"{a.name}: {n} images, {(time.time() - t0) / n:.2f} s each", flush=True)
    print(f"{a.name}: done, {n} new images", flush=True)


if __name__ == "__main__":
    main()
