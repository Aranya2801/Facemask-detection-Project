"""Face localisation with OpenCV's ResNet-10 SSD (res10_300x300)."""
from dataclasses import dataclass

import cv2
import numpy as np

from .config import CROP_PAD, FACE_PROTO, FACE_WEIGHTS


@dataclass
class Box:
    x1: int
    y1: int
    x2: int
    y2: int
    score: float = 1.0

    @property
    def w(self):
        return self.x2 - self.x1

    @property
    def h(self):
        return self.y2 - self.y1

    def as_xywh(self):
        return [self.x1, self.y1, self.w, self.h]


class FaceDetector:
    def __init__(self, proto=FACE_PROTO, weights=FACE_WEIGHTS, min_score=0.5,
                 min_size=16, input_size=300):
        if not hasattr(cv2.dnn, "readNetFromCaffe"):
            # OpenCV 5 removed the Caffe importer
            raise RuntimeError("res10 SSD needs OpenCV 4.x: pip install 'opencv-python<5'")
        self.net = cv2.dnn.readNetFromCaffe(str(proto), str(weights))
        self.min_score = min_score
        self.min_size = min_size
        self.input_size = input_size

    def detect(self, image):
        h, w = image.shape[:2]
        blob = cv2.dnn.blobFromImage(image, 1.0, (self.input_size, self.input_size),
                                     (104.0, 177.0, 123.0))
        self.net.setInput(blob)
        out = self.net.forward()[0, 0]  # (N, 7): _, _, score, x1, y1, x2, y2

        boxes = []
        for row in out:
            score = float(row[2])
            if score < self.min_score:
                continue
            x1, y1, x2, y2 = (row[3:7] * [w, h, w, h]).astype(int)
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            if x2 - x1 < self.min_size or y2 - y1 < self.min_size:
                continue
            # plain ints: numpy int64 breaks json.dumps in the API
            boxes.append(Box(int(x1), int(y1), int(x2), int(y2), score))
        return boxes


def crop_face(image, box, pad=CROP_PAD):
    """Crop a box with asymmetric context padding, clipped to the image."""
    h, w = image.shape[:2]
    pl, pt, pr, pb = pad
    x1 = int(round(box.x1 - pl * box.w))
    y1 = int(round(box.y1 - pt * box.h))
    x2 = int(round(box.x2 + pr * box.w))
    y2 = int(round(box.y2 + pb * box.h))
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    return image[y1:y2, x1:x2]


def iou(a, b):
    ix1, iy1 = max(a.x1, b.x1), max(a.y1, b.y1)
    ix2, iy2 = min(a.x2, b.x2), min(a.y2, b.y2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    union = a.w * a.h + b.w * b.h - inter
    return inter / union if union > 0 else 0.0


def match_boxes(gt, pred, thr=0.5):
    """Greedy one-to-one matching by IoU. Returns list of (gt_idx, pred_idx or None)."""
    pairs = sorted(((iou(g, p), i, j) for i, g in enumerate(gt) for j, p in enumerate(pred)),
                   reverse=True)
    used_g, used_p, matches = set(), set(), {}
    for v, i, j in pairs:
        if v < thr:
            break
        if i in used_g or j in used_p:
            continue
        used_g.add(i)
        used_p.add(j)
        matches[i] = j
    return [(i, matches.get(i)) for i in range(len(gt))]


def to_model_input(crop_bgr, size):
    """BGR crop -> RGB float32 (size, size, 3) in [0, 255]."""
    interp = cv2.INTER_AREA if max(crop_bgr.shape[:2]) > size else cv2.INTER_LINEAR
    img = cv2.resize(crop_bgr, (size, size), interpolation=interp)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32)
