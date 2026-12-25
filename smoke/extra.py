"""Two follow-up checks on the 8-bit smoke detectors.

1. Is the loss a shift in confidence that a new alert threshold would undo? For each 8-bit model, find the
   threshold that raises an alarm on as many smoke frames as the 32-bit model does at 0.35, and count the false
   alarms there; and the threshold with no more false alarms than the 32-bit model, and count the smoke frames.
2. Does one fire service lose more boxes at equal 32-bit confidence? Boxes found by the 32-bit model at 0.35 are
   binned by its confidence; a Mantel-Haenszel odds ratio compares losses for SDIS 77 against the other services.

python smoke/extra.py results/detections.jsonl --out results/extra.json
"""
import argparse
import json
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from analyze import match  # noqa: E402

ALERT = 0.35


def mh_or(strata):
    num = den = 0.0
    for a, b, c, d in strata:
        n = a + b + c + d
        if n:
            num += a * d / n
            den += b * c / n
    return num / den if den else float("inf")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("detections")
    ap.add_argument("--out", required=True)
    ap.add_argument("--boot", type=int, default=1000)
    a = ap.parse_args()
    recs = defaultdict(dict)
    for line in open(a.detections):
        r = json.loads(line)
        recs[r["model"]][r["image_name"]] = r
    names = sorted(recs["fp32"])
    gt = {n: np.array(recs["fp32"][n]["gt"], float).reshape(-1, 4) for n in names}
    smoke = np.array([len(gt[n]) > 0 for n in names])
    partner = np.array([recs["fp32"][n]["partner"] for n in names])

    def top(model):
        return np.array([max([d[4] for d in recs[model][n]["det"]], default=0.0) for n in names])

    def box_conf(model):  # per GT box, confidence of the detection matched to it (IoU >= 0.1), 0 if none
        out, part = [], []
        for n in names:
            det = np.array(recs[model][n]["det"], float).reshape(-1, 5)
            out.append(match(det, gt[n], 0.1)[1])
            part += [recs["fp32"][n]["partner"]] * len(gt[n])
        return np.concatenate(out), np.array(part)

    f_top = top("fp32")
    f_rec, f_far = (f_top[smoke] >= ALERT).mean(), (f_top[~smoke] >= ALERT).mean()
    f_box, gpart = box_conf("fp32")
    res = {"fp32_at_0.35": {"smoke_frames": f_rec, "clear_frames": f_far, "n_clear": int((~smoke).sum())}, "models": {}}
    grid = np.round(np.arange(0.05, 0.6001, 0.005), 3)
    for model in recs:
        if model in ("fp32", "fp32_prep") or len(recs[model]) < len(names):
            continue
        t_ = top(model)
        rec = np.array([(t_[smoke] >= g).mean() for g in grid])
        far = np.array([(t_[~smoke] >= g).mean() for g in grid])
        i_rec = int(np.max(np.where(rec >= f_rec)[0])) if (rec >= f_rec).any() else None   # highest such threshold
        i_far = int(np.min(np.where(far <= f_far)[0])) if (far <= f_far).any() else None   # lowest such threshold
        d = {"threshold_same_smoke_frames": float(grid[i_rec]) if i_rec is not None else None,
             "smoke_frames_there": float(rec[i_rec]) if i_rec is not None else None,
             "clear_frames_there": float(far[i_rec]) if i_rec is not None else None,
             "threshold_same_false_alarms": float(grid[i_far]) if i_far is not None else None,
             "smoke_frames_at_same_false_alarms": float(rec[i_far]) if i_far is not None else None,
             "clear_frames_at_same_false_alarms": float(far[i_far]) if i_far is not None else None}
        # boxes found by the 32-bit model at 0.35, lost by this model at 0.35, by partner, at equal 32-bit confidence
        q_box, _ = box_conf(model)
        found = f_box >= ALERT
        lost = found & (q_box < ALERT)
        bins = np.digitize(f_box, [0.45, 0.6, 0.75])
        is77 = gpart == "sdis-77"
        others = np.isin(gpart, ["sdis-07", "force-06"])
        idx = np.where(found & (is77 | others))[0]

        def stats(sample):
            st = [[0, 0, 0, 0] for _ in range(4)]
            for j in sample:
                k = bins[j]
                if is77[j]:
                    st[k][0 if lost[j] else 1] += 1
                else:
                    st[k][2 if lost[j] else 3] += 1
            return mh_or(st)
        orr = stats(idx)
        rng = np.random.default_rng(0)
        boots = sorted(stats(rng.choice(idx, len(idx))) for _ in range(a.boot))
        d["boxes_lost_share_by_partner"] = {p: float(lost[found & (gpart == p)].mean()) for p in ["sdis-07", "force-06", "sdis-77"]}
        d["fp32_conf_median_found_by_partner"] = {p: float(np.median(f_box[found & (gpart == p)])) for p in ["sdis-07", "force-06", "sdis-77"]}
        d["sdis77_vs_others_or_equal_conf"] = [orr, boots[int(0.025 * a.boot)], boots[int(0.975 * a.boot)]]
        d["model_bytes"] = os.path.getsize(f"models/{model}.onnx") if os.path.exists(f"models/{model}.onnx") else None
        res["models"][model] = d
        print(model, json.dumps(d))
    res["fp32_bytes"] = os.path.getsize("ext/yolov11s_v8.3.0/best.onnx")
    # sanity: the shape-fixed, pre-processed 32-bit graph used for quantization against the original
    if "fp32_prep" in recs:
        diffs = []
        for n, r in recs["fp32_prep"].items():
            a_, b_ = max([x[4] for x in r["det"]], default=0.0), max([x[4] for x in recs["fp32"][n]["det"]], default=0.0)
            diffs.append(abs(a_ - b_))
        res["fp32_prep_max_top_conf_diff"] = float(max(diffs))
        print("fp32_prep vs fp32, largest difference in top confidence over", len(diffs), "frames:", max(diffs))
    print("fp32 at 0.35:", res["fp32_at_0.35"])
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
