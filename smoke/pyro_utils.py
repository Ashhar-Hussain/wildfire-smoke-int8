# Pre- and post-processing copied from Pyronear's pyro-predictor (pyro_predictor/utils.py and vision.py),
# so that the model is run exactly as the deployed engine runs it.
# Copyright (C) 2022-2026, Pyronear. Licensed under the Apache License 2.0:
# https://www.apache.org/licenses/LICENSE-2.0 (see NOTICE in this repository).
# Changes: the functions are gathered in one file; post_process takes the confidence threshold as an argument
# and keeps at most the 4,000 most confident candidates before suppression, so very low thresholds stay fast.

import cv2
import numpy as np

# Two boxes are the same detection above this IoU (Pyronear's value).
MIN_IOU = 0.01


def xywh2xyxy(x: np.ndarray):
    y = np.copy(x)
    y[..., 0] = x[..., 0] - x[..., 2] / 2
    y[..., 1] = x[..., 1] - x[..., 3] / 2
    y[..., 2] = x[..., 0] + x[..., 2] / 2
    y[..., 3] = x[..., 1] + x[..., 3] / 2
    return y


def letterbox(im: np.ndarray, new_shape=(1024, 1024), color=(114, 114, 114), auto=False, stride=32):
    im = np.asarray(im)
    shape = im.shape[:2]
    if isinstance(new_shape, int):
        new_shape = (new_shape, new_shape)
    r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
    new_unpad = int(round(shape[1] * r)), int(round(shape[0] * r))
    dw, dh = new_shape[1] - new_unpad[0], new_shape[0] - new_unpad[1]
    if auto:
        dw, dh = np.mod(dw, stride), np.mod(dh, stride)
    dw /= 2
    dh /= 2
    if shape[::-1] != new_unpad:
        im = cv2.resize(im, new_unpad, interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    h, w = im.shape[:2]
    im_b = np.empty((h + top + bottom, w + left + right, 3), dtype=np.uint8)
    im_b[:] = np.asarray(color).astype(np.uint8)
    im_b[top:top + h, left:left + w, :] = im
    return im_b, (left, top)


def box_iou(box1: np.ndarray, box2: np.ndarray, eps: float = 1e-7):
    """IoU matrix of shape (len(box2), len(box1)) for boxes in x1, y1, x2, y2."""
    (a1, a2), (b1, b2) = np.split(box1, 2, 1), np.split(box2, 2, 1)
    area1 = (a2 - a1).prod(1)
    area2 = (b2 - b1).prod(1)
    inter_w = np.minimum(box1[:, 2], box2[:, None, 2]) - np.maximum(box1[:, 0], box2[:, None, 0])
    inter_h = np.minimum(box1[:, 3], box2[:, None, 3]) - np.maximum(box1[:, 1], box2[:, None, 1])
    inter_w.clip(0, out=inter_w)
    inter_h.clip(0, out=inter_h)
    inter = np.multiply(inter_w, inter_h, dtype=np.result_type(area1.dtype, area2.dtype))
    return inter / (area1 + area2[:, None] - inter + eps)


def nms(boxes: np.ndarray, overlap_thresh: float = MIN_IOU):
    """Pyronear's suppression: a box is removed if it overlaps any higher-confidence box above the threshold."""
    boxes = boxes[boxes[:, -1].argsort()]
    if len(boxes) == 0:
        return boxes
    keep = np.empty(len(boxes), dtype=bool)
    columns = np.arange(len(boxes))
    block = 128
    for start in range(0, len(boxes), block):
        end = min(start + block, len(boxes))
        overlaps = box_iou(boxes[start:, :4], boxes[start:end, :4]) > overlap_thresh
        overlaps &= columns[None, start:] > np.arange(start, end)[:, None]
        keep[start:end] = ~overlaps.any(axis=1)
    return boxes[keep]


def prep_process(rgb: np.ndarray, imgsz: int = 1024):
    """RGB uint8 image -> (1, 3, imgsz, imgsz) float32 in [0, 1], and the (left, top) padding."""
    img, pad = letterbox(rgb, imgsz)
    x = np.ascontiguousarray(img.transpose((2, 0, 1)), dtype=np.float32)[None, ...]
    x /= 255.0
    return x, pad


def post_process(pred: np.ndarray, pad, conf: float, imgsz: int = 1024, max_det: int = 300):
    """Raw output (5, anchors) -> detections (n, 5): x1, y1, x2, y2 normalised to the image, confidence."""
    pred = pred[:, pred[-1, :] > conf]
    pred = np.transpose(pred)
    pred = xywh2xyxy(pred)
    pred = pred[pred[:, 4].argsort()]
    if len(pred) > 4000:
        pred = pred[-4000:]
    pred = nms(pred)
    pred = pred[::-1][:max_det]
    if len(pred) == 0:
        return np.zeros((0, 5), dtype=np.float32)
    left, top = pad
    pred = pred.copy()
    pred[:, :4:2] -= left
    pred[:, 1:4:2] -= top
    pred[:, :4:2] /= imgsz - 2 * left
    pred[:, 1:4:2] /= imgsz - 2 * top
    return np.clip(pred, 0, 1).astype(np.float32)
