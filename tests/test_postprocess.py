import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from main import postprocess  # noqa: E402


def det(cx, cy, w, h, class_id, score, n_classes=80):
    row = np.zeros(5 + n_classes, dtype=np.float32)
    row[:4] = [cx, cy, w, h]
    row[4] = score
    row[5 + class_id] = score
    return row


def test_converts_normalised_centre_boxes_to_pixels():
    outputs = [np.array([det(0.5, 0.5, 0.2, 0.4, class_id=0, score=0.9)])]
    result = postprocess(outputs, width=640, height=480)
    assert len(result) == 1
    box, conf, cls = result[0]
    assert box == [256, 144, 128, 192]
    assert cls == 0 and abs(conf - 0.9) < 1e-6


def test_filters_low_confidence():
    outputs = [np.array([det(0.5, 0.5, 0.2, 0.2, 2, 0.3)])]
    assert postprocess(outputs, 640, 480, conf_threshold=0.5) == []


def test_nms_removes_overlapping_duplicates_but_keeps_separate_objects():
    outputs = [np.array([
        det(0.50, 0.50, 0.2, 0.2, 0, 0.90),
        det(0.51, 0.50, 0.2, 0.2, 0, 0.80),   # near-duplicate of the first box
        det(0.10, 0.10, 0.1, 0.1, 2, 0.70),   # a separate object
    ])]
    result = postprocess(outputs, 640, 480, conf_threshold=0.5, nms_threshold=0.4)
    assert sorted(cls for _, _, cls in result) == [0, 2]


def test_empty_outputs():
    assert postprocess([np.zeros((0, 85), dtype=np.float32)], 640, 480) == []
