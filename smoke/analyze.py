"""Compare the 8-bit smoke detectors with the deployed 32-bit one on the same validation images.

  python smoke/analyze.py results/detections.jsonl --out results/summary.json
"""

import argparse
import json
from collections import defaultdict
from datetime import datetime

import numpy as np
from scipy.stats import binomtest

THRESHOLDS = [0.05, 0.15, 0.35]  # per-frame model threshold, Classifier default, engine alert threshold
MAIN_PARTNERS = ["sdis-07", "force-06", "sdis-77"]


def iou_matrix(a, b):
    """IoU between boxes a (n, 4) and b (m, 4) -> (n, m)."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)


def match(det, gt, thr):
    """Greedy matching by confidence. Returns per-detection TP flags and, per GT box, the confidence of the
    detection that matched it (0 when unmatched)."""
    tp = np.zeros(len(det), dtype=bool)
    gt_conf = np.zeros(len(gt))
    if len(det) == 0 or len(gt) == 0:
        return tp, gt_conf
    ious = iou_matrix(det[:, :4], gt)
    taken = np.zeros(len(gt), dtype=bool)
    for i in np.argsort(-det[:, 4]):
        cand = np.where(~taken & (ious[i] >= thr))[0]
        if len(cand):
            j = cand[np.argmax(ious[i, cand])]
            taken[j] = True
            tp[i] = True
            gt_conf[j] = det[i, 4]
    return tp, gt_conf


def average_precision(conf, tp, n_gt):
    if n_gt == 0 or len(conf) == 0:
        return float("nan")
    order = np.argsort(-conf, kind="stable")
    tp = tp[order]
    ctp = np.cumsum(tp)
    cfp = np.cumsum(~tp)
    recall = ctp / n_gt
    precision = ctp / np.maximum(ctp + cfp, 1)
    mrec = np.concatenate([[0], recall, [recall[-1]]])
    mpre = np.concatenate([[1], precision, [0]])
    mpre = np.maximum.accumulate(mpre[::-1])[::-1]
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def mcnemar(b, c):
    return float(binomtest(b, b + c, 0.5).pvalue) if b + c else 1.0


def sequences(images):
    """Group smoke images into events: same camera, frames less than 30 minutes apart."""
    rows = sorted((im["camera_key"], im["time"], name) for name, im in images.items() if len(im["gt"]))
    seqs, last = [], None
    for cam, t, name in rows:
        if last and last[0] == cam and (t - last[1]).total_seconds() < 1800:
            seqs[-1].append(name)
        else:
            seqs.append([name])
        last = (cam, t)
    return seqs


def rate(mask):
    return float(mask.mean()) if mask.size else float("nan")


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
    base = recs["fp32"]
    names = sorted(base)
    images = {}
    for n in names:
        r = base[n]
        images[n] = {"partner": r["partner"], "gt": np.array(r["gt"], dtype=float).reshape(-1, 4),
                     "camera_key": f'{r["partner"]}/{r["camera"]}',
                     "time": datetime.strptime(r["date"], "%Y-%m-%dT%H-%M-%S")}
    smoke = np.array([len(images[n]["gt"]) > 0 for n in names])
    partner = np.array([images[n]["partner"] for n in names])
    gt_area = np.concatenate([(g[:, 2] - g[:, 0]) * (g[:, 3] - g[:, 1]) for g in (images[n]["gt"] for n in names)])
    terciles = np.quantile(gt_area, [1 / 3, 2 / 3])
    seqs = sequences(images)
    rng = np.random.default_rng(0)
    boots = [rng.integers(0, len(names), len(names)) for _ in range(a.boot)]
    ngt = np.array([len(images[n]["gt"]) for n in names])

    per_model = {}
    for model, rs in recs.items():
        if not all(n in rs for n in names):
            print(f"skip {model}: {sum(n in rs for n in names)} of {len(names)} images")
            continue
        dets = [np.array(rs[n]["det"], dtype=float).reshape(-1, 5) for n in names]
        out = {"ms_median": float(np.median([rs[n]["ms"] for n in names]))}
        for thr in (0.5, 0.1):  # AP at IoU 0.5 and 0.1 (smoke boxes are loose), bootstrap over images
            per_img = [match(d, images[n]["gt"], thr) for d, n in zip(dets, names)]
            conf = [d[:, 4] for d in dets]
            tps = [p[0] for p in per_img]
            ap_all = average_precision(np.concatenate(conf), np.concatenate(tps), ngt.sum())
            bs = [average_precision(np.concatenate([conf[i] for i in idx]), np.concatenate([tps[i] for i in idx]),
                                    ngt[idx].sum()) for idx in boots]
            out[f"ap{int(thr * 100)}"] = [ap_all, *np.percentile(bs, [2.5, 97.5]).tolist()]
            if thr == 0.1:
                out["_gt_best"] = [p[1] for p in per_img]
        out["_top"] = np.array([d[:, 4].max() if len(d) else 0.0 for d in dets])
        per_model[model] = out

    summary = {"n_images": len(names), "n_smoke_images": int(smoke.sum()), "n_boxes": int(len(gt_area)),
               "n_sequences": len(seqs), "area_terciles": terciles.tolist(),
               "partners": {p: int((partner == p).sum()) for p in sorted(set(partner))}, "models": {}}
    gt_partner = np.concatenate([[images[n]["partner"]] * len(images[n]["gt"]) for n in names])
    area_bin = np.digitize(gt_area, terciles)  # 0 small, 1 medium, 2 large
    f = per_model["fp32"]
    f_box = np.concatenate(f["_gt_best"])
    idx = {n: i for i, n in enumerate(names)}
    for model, m in per_model.items():
        res = {"ms_median": m["ms_median"], "ap50": m["ap50"], "ap10": m["ap10"], "by_threshold": {}}
        box = np.concatenate(m["_gt_best"])
        for t in THRESHOLDS:
            alarm, falarm = m["_top"] >= t, f["_top"] >= t
            found, ffound = box >= t, f_box >= t
            lost_img = int((falarm & ~alarm & smoke).sum())
            gained_img = int((~falarm & alarm & smoke).sum())
            d = {
                "smoke_images_alarmed": rate(alarm[smoke]),
                "clear_images_alarmed": rate(alarm[~smoke]),
                "smoke_images_lost": lost_img,
                "smoke_images_gained": gained_img,
                "mcnemar_p_smoke": mcnemar(lost_img, gained_img),
                "clear_images_new_alarms": int((~falarm & alarm & ~smoke).sum()),
                "clear_images_alarms_dropped": int((falarm & ~alarm & ~smoke).sum()),
                "image_flips": rate(alarm != falarm),
                "boxes_found": rate(found),
                "boxes_lost": int((ffound & ~found).sum()),
                "boxes_gained": int((~ffound & found).sum()),
                "mcnemar_p_boxes": mcnemar(int((ffound & ~found).sum()), int((~ffound & found).sum())),
                "boxes_found_by_size": [rate(found[area_bin == k]) for k in range(3)],
                "boxes_lost_by_size": [int((ffound & ~found & (area_bin == k)).sum()) for k in range(3)],
                "boxes_found_fp32_by_size": [int((ffound & (area_bin == k)).sum()) for k in range(3)],
                "smoke_images_alarmed_by_partner": {p: rate(alarm[smoke & (partner == p)]) for p in MAIN_PARTNERS},
                "boxes_lost_by_partner": {p: int((ffound & ~found & (gt_partner == p)).sum()) for p in MAIN_PARTNERS},
                "boxes_found_fp32_by_partner": {p: int((ffound & (gt_partner == p)).sum()) for p in MAIN_PARTNERS},
            }
            caught = np.array([any(alarm[idx[n]] for n in s) for s in seqs])
            fcaught = np.array([any(falarm[idx[n]] for n in s) for s in seqs])
            first = [next((k for k, n in enumerate(s) if alarm[idx[n]]), None) for s in seqs]
            ffirst = [next((k for k, n in enumerate(s) if falarm[idx[n]]), None) for s in seqs]
            later = sum(1 for x, y in zip(first, ffirst) if x is not None and y is not None and x > y)
            earlier = sum(1 for x, y in zip(first, ffirst) if x is not None and y is not None and x < y)
            d.update({"events_caught": rate(caught), "events_lost": int((fcaught & ~caught).sum()),
                      "events_gained": int((~fcaught & caught).sum()), "events_caught_later": int(later),
                      "events_caught_earlier": int(earlier)})
            res["by_threshold"][str(t)] = d
        both = (box > 0) & (f_box > 0)
        res["matched_conf_shift_mean"] = float((box[both] - f_box[both]).mean()) if both.any() else None
        res["matched_conf_shift_by_size"] = [float((box[both & (area_bin == k)] - f_box[both & (area_bin == k)]).mean())
                                             if (both & (area_bin == k)).any() else None for k in range(3)]
        res["matched_conf_shift_by_partner"] = {p: float((box[both & (gt_partner == p)] - f_box[both & (gt_partner == p)]).mean())
                                                if (both & (gt_partner == p)).any() else None for p in MAIN_PARTNERS}
        summary["models"][model] = res
    with open(a.out, "w") as fo:
        json.dump(summary, fo, indent=1)

    print(f'{summary["n_images"]} images ({summary["n_smoke_images"]} with smoke, {summary["n_boxes"]} boxes, '
          f'{summary["n_sequences"]} smoke sequences)')
    for model, res in summary["models"].items():
        t = res["by_threshold"]["0.35"]
        t5 = res["by_threshold"]["0.05"]
        print(f'{model:16s} AP50 {res["ap50"][0]:.3f} AP10 {res["ap10"][0]:.3f} | @0.05 smoke {t5["smoke_images_alarmed"]:.3f} '
              f'clear {t5["clear_images_alarmed"]:.3f} | @0.35 smoke {t["smoke_images_alarmed"]:.3f} '
              f'lost {t["smoke_images_lost"]} gained {t["smoke_images_gained"]} p={t["mcnemar_p_smoke"]:.3g} '
              f'events {t["events_caught"]:.3f} lost {t["events_lost"]} | {res["ms_median"]:.0f} ms')


if __name__ == "__main__":
    main()
