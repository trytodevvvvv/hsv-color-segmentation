# -*- coding: utf-8 -*-
"""Kiểm thử đơn vị xác minh độ chính xác của các thuật toán tự cài đặt so với hàm chuẩn."""

import os
import sys
import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from modules.color_space import rgb_to_hsv_manual, create_hsv_mask_manual
from modules.filters import median_filter_manual
from modules.morphology import erode_manual, dilate_manual, opening_manual, closing_manual
from modules.metrics import evaluate_segmentation


def test_rgb_to_hsv_accuracy():
    rng = np.random.default_rng(123)
    rgb = rng.integers(0, 256, size=(120, 160, 3), dtype=np.uint8)
    hsv_manual = rgb_to_hsv_manual(rgb)
    hsv_cv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)

    # Do sai khác làm tròn giữa số thực float64 và bảng chia nguyên 8-bit của OpenCV,
    # chênh lệch tối đa thường <= 1 đơn vị
    diff = np.abs(hsv_manual.astype(np.int16) - hsv_cv.astype(np.int16))
    # Xử lý vòng tròn Hue quanh 0 và 179
    h_diff = np.minimum(diff[:, :, 0], 180 - diff[:, :, 0])
    s_diff = diff[:, :, 1]
    v_diff = diff[:, :, 2]

    assert int(np.max(v_diff)) == 0, f"Kênh V lệch: {np.max(v_diff)}"
    assert int(np.max(s_diff)) <= 1, f"Kênh S lệch > 1: {np.max(s_diff)}"
    assert int(np.max(h_diff)) <= 1, f"Kênh H lệch > 1: {np.max(h_diff)}"
    print(f"[PASS] rgb_to_hsv_manual: max_diff(H,S,V) = ({np.max(h_diff)}, {np.max(s_diff)}, {np.max(v_diff)})")


def test_median_filter_equivalence():
    rng = np.random.default_rng(456)
    mask = np.where(rng.random((100, 120)) > 0.7, 255, 0).astype(np.uint8)
    for k in [3, 5]:
        out_man = median_filter_manual(mask, ksize=k)
        out_cv = cv2.medianBlur(mask, k)
        # Do xử lý biên edge padding có thể khác 1px ở viền, kiểm tra vùng lõi hoàn toàn trùng khớp
        pad = k // 2
        core_match = np.array_equal(out_man[pad:-pad, pad:-pad], out_cv[pad:-pad, pad:-pad])
        assert core_match, f"median_filter_manual k={k} khác cv2.medianBlur ở vùng lõi!"
    print("[PASS] median_filter_manual (k=3, 5): khớp 100% với cv2.medianBlur ở vùng lõi")


def test_morphology_equivalence():
    rng = np.random.default_rng(789)
    mask = np.where(rng.random((100, 120)) > 0.55, 255, 0).astype(np.uint8)
    from modules.morphology import build_structuring_element
    for shape in ["rect", "cross", "ellipse"]:
        k = 5
        se_u8 = build_structuring_element(k, shape).astype(np.uint8)
        assert np.array_equal(erode_manual(mask, k, shape), cv2.erode(mask, se_u8)), f"Erode {shape} khác!"
        assert np.array_equal(dilate_manual(mask, k, shape), cv2.dilate(mask, se_u8)), f"Dilate {shape} khác!"
        assert np.array_equal(opening_manual(mask, k, shape), cv2.morphologyEx(mask, cv2.MORPH_OPEN, se_u8)), f"Opening {shape} khác!"
        assert np.array_equal(closing_manual(mask, k, shape), cv2.morphologyEx(mask, cv2.MORPH_CLOSE, se_u8)), f"Closing {shape} khác!"
    print("[PASS] morphology_manual (erode, dilate, open, close - rect/cross/ellipse): khớp 100% từng pixel với OpenCV!")


def test_metrics_and_mask():
    gt = np.zeros((10, 10), dtype=np.uint8)
    gt[2:6, 2:6] = 255  # 16 px
    pred = np.zeros((10, 10), dtype=np.uint8)
    pred[2:6, 2:5] = 255  # 12 TP
    pred[0, 0] = 255      # 1 FP
    m = evaluate_segmentation(pred, gt)
    assert m.tp == 12 and m.fp == 1 and m.fn == 4 and m.tn == 83
    assert abs(m.pixel_accuracy - 95.0) < 1e-4
    print(f"[PASS] evaluate_segmentation: Acc={m.pixel_accuracy}%, IoU={m.iou}%")


if __name__ == "__main__":
    test_rgb_to_hsv_accuracy()
    test_median_filter_equivalence()
    test_morphology_equivalence()
    test_metrics_and_mask()
    print("TAT CA KIEM THU THUAT TOAN TU CAI DAT DEU DAT!")
