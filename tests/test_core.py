import numpy as np
import pandas as pd
import pytest

from facemask.config import CLASSES
from facemask.data import group_split
from facemask.dedup import dhash, hash_pair, merge_groups, near_duplicate_pairs, thumb, verify_pairs
from facemask.faces import Box, crop_face, iou, match_boxes
from facemask.metrics import ece, fit_temperature, softmax


def test_class_order_is_fixed():
    # index 2 must stay "mask_incorrect" - exported models depend on it
    assert CLASSES == ("with_mask", "without_mask", "mask_incorrect")


def _img(seed, size=64):
    rng = np.random.default_rng(seed)
    return rng.integers(0, 255, (size, size, 3), dtype=np.uint8)


def test_flipped_copy_is_found():
    a = _img(0)
    b = a[:, ::-1].copy()
    c = _img(1)
    hs, fs = zip(*(hash_pair(x) for x in (a, b, c)))
    pairs = near_duplicate_pairs(hs, fs, max_dist=4)
    assert (0, 1) in pairs
    assert all(2 not in p for p in pairs)


def test_verify_rejects_different_images():
    a, c = _img(0), _img(1)
    th = [thumb(a), thumb(c)]
    assert verify_pairs([(0, 1)], th, th) == []
    assert verify_pairs([(0, 0)], th, th) == [(0, 0)]


def test_dhash_stable_under_resize():
    import cv2
    # pure noise has no structure to hash; blur it into something photo-like
    a = cv2.GaussianBlur(_img(5, 128), (0, 0), 8)
    b = cv2.resize(a, (100, 100), interpolation=cv2.INTER_AREA)
    assert bin(dhash(a) ^ dhash(b)).count("1") <= 6


def test_merge_groups_is_transitive():
    g = merge_groups(["a", "b", "c", "a"], [(1, 2)])
    assert g[0] == g[3]
    assert g[1] == g[2]
    assert g[0] != g[1]


def test_group_split_never_splits_a_group():
    rng = np.random.default_rng(0)
    n = 600
    df = pd.DataFrame({
        "source": rng.choice(["a", "b"], n),
        "label": rng.choice(["with_mask", "without_mask", "mask_incorrect"], n, p=[.6, .35, .05]),
        "group": rng.integers(0, 150, n),
    })
    s = group_split(df)
    assert set(s) == {"train", "val", "test"}
    assert (df.assign(s=s).groupby("group").s.nunique() == 1).all()
    share = s.value_counts(normalize=True)
    assert 0.6 < share["train"] < 0.8


def test_iou_and_matching():
    a, b = Box(0, 0, 10, 10), Box(5, 0, 15, 10)
    assert iou(a, a) == 1
    assert iou(a, b) == pytest.approx(50 / 150)
    m = match_boxes([a, Box(100, 100, 120, 120)], [b, a], thr=0.5)
    assert m == [(0, 1), (1, None)]


def test_crop_is_clipped_to_image():
    img = np.zeros((50, 40, 3), np.uint8)
    c = crop_face(img, Box(30, 40, 40, 50))
    assert c.shape[0] > 0 and c.shape[1] > 0
    assert c.shape[0] <= 50 and c.shape[1] <= 40


def test_ece_zero_for_perfect_calibration():
    y = np.array([0, 1, 1, 0])
    p = np.eye(2)[y]
    assert ece(p, y) == pytest.approx(0)


def test_temperature_recovers_overconfidence():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 3, 4000)
    true_logits = rng.normal(0, 1, (4000, 3))
    true_logits[np.arange(4000), y] += 1.0
    # sample labels from the calibrated distribution, then make the model 3x overconfident
    p = softmax(true_logits)
    y = np.array([rng.choice(3, p=pi) for pi in p])
    t = fit_temperature(true_logits * 3, y)
    assert 2.4 < t < 3.6


def test_face_detector_output_is_json_safe():
    import json
    import cv2
    from facemask.faces import FaceDetector
    img = cv2.imread("reports/figures/demo_fmd_test.jpg")
    boxes = FaceDetector().detect(img)
    assert boxes
    json.dumps([b.as_xywh() for b in boxes])
