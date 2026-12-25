"""Read Pyro-SDIS (pyronear/pyro-sdis on the Hugging Face Hub, Apache 2.0) straight from its parquet files."""

import io

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

META = ["image_name", "partner", "camera", "date", "annotations"]


def parse_boxes(text):
    """YOLO lines 'cls xc yc w h' (normalised) -> array (n, 4) of x1, y1, x2, y2."""
    rows = []
    for line in (text or "").strip().splitlines():
        parts = line.split()
        if len(parts) != 5:
            continue
        _, xc, yc, w, h = map(float, parts)
        rows.append([xc - w / 2, yc - h / 2, xc + w / 2, yc + h / 2])
    return np.array(rows, dtype=np.float32).reshape(-1, 4)


def read_meta(path):
    return pq.read_table(path, columns=META).to_pandas()


def iter_images(path, names=None, batch_rows=16):
    """Yield (meta dict, RGB uint8 array, gt boxes) for every row, or only for image names in `names`."""
    pf = pq.ParquetFile(path)
    for batch in pf.iter_batches(batch_size=batch_rows, columns=["image"] + META):
        cols = batch.to_pydict()
        for i in range(len(cols["image_name"])):
            name = cols["image_name"][i]
            if names is not None and name not in names:
                continue
            img = cols["image"][i]
            data = img["bytes"] if isinstance(img, dict) else img
            rgb = np.asarray(Image.open(io.BytesIO(data)).convert("RGB"))
            meta = {k: cols[k][i] for k in META if k != "annotations"}
            yield meta, rgb, parse_boxes(cols["annotations"][i])
