"""Face detection + mask classification for whole frames."""
import os
from dataclasses import asdict, dataclass, field

import numpy as np

from .classifier import MaskClassifier
from .config import CLASSES, DEFAULT_CALIBRATION, DEFAULT_CLASSIFIER
from .faces import FaceDetector, crop_face, to_model_input


@dataclass
class Detection:
    bbox: list            # x, y, w, h
    label: str            # one of CLASSES, or "uncertain"
    confidence: float
    face_score: float
    probs: dict = field(default_factory=dict)

    def to_dict(self):
        return asdict(self)


class MaskDetector:
    """
    Example:
        det = MaskDetector()
        for d in det(frame):
            print(d.label, d.confidence, d.bbox)

    min_confidence: predictions below this (after temperature scaling) are
    reported as "uncertain" instead of being forced into a class.
    face_input: SSD input resolution. 300 is the stock setting; 600 roughly
    doubles recall on crowd scenes with small faces (see reports/RESULTS.md)
    at ~3x the detector cost and more false boxes.
    """

    def __init__(self, classifier_path=DEFAULT_CLASSIFIER, calibration=DEFAULT_CALIBRATION,
                 face_score=0.5, min_confidence=0.6, face_input=300):
        if not os.path.exists(classifier_path):
            raise FileNotFoundError(
                f"classifier not found: {classifier_path}. Train one with scripts/train.py "
                "or download mask_classifier.keras from the releases page.")
        self.faces = FaceDetector(min_score=face_score, input_size=face_input)
        self.clf = MaskClassifier(classifier_path, calibration)
        self.min_confidence = min_confidence

    def __call__(self, frame_bgr):
        boxes = self.faces.detect(frame_bgr)
        if not boxes:
            return []
        crops = np.stack([to_model_input(crop_face(frame_bgr, b), self.clf.size) for b in boxes])
        probs = self.clf.predict(crops)
        out = []
        for b, p in zip(boxes, probs):
            k = int(p.argmax())
            label = self.clf.classes[k] if p[k] >= self.min_confidence else "uncertain"
            out.append(Detection(b.as_xywh(), label, float(p[k]), round(b.score, 3),
                                 {c: round(float(v), 4) for c, v in zip(self.clf.classes, p)}))
        return out


def frame_stats(dets):
    counts = {c: 0 for c in CLASSES + ("uncertain",)}
    for d in dets:
        counts[d.label] += 1
    decided = sum(counts[c] for c in CLASSES)
    counts["total"] = len(dets)
    counts["compliance_rate"] = (100.0 * counts["with_mask"] / decided) if decided else None
    return counts
