# -*- coding: utf-8 -*-
"""Module đánh giá định lượng kết quả phân đoạn pixel so với ảnh nhãn tham chiếu (Ground Truth)."""

from dataclasses import dataclass
import numpy as np


@dataclass
class SegmentationMetrics:
    """Kết quả đánh giá định lượng cấp độ pixel."""

    tp: int
    fp: int
    fn: int
    tn: int
    total_pixels: int
    pixel_accuracy: float
    iou: float
    precision: float
    recall: float
    dice_f1: float


def evaluate_segmentation(pred_mask: np.ndarray, gt_mask: np.ndarray) -> SegmentationMetrics:
    """Tính các chỉ số đánh giá tỷ lệ pixel phân đoạn đúng dựa trên ma trận nhầm lẫn.

    - Pixel Accuracy = (TP + TN) / Total * 100 (%)
    - IoU (Jaccard)  = TP / (TP + FP + FN) * 100 (%)
    - Precision      = TP / (TP + FP) * 100 (%)
    - Recall         = TP / (TP + FN) * 100 (%)
    - Dice (F1)      = 2*TP / (2*TP + FP + FN) * 100 (%)
    """
    if pred_mask.shape[:2] != gt_mask.shape[:2]:
        raise ValueError(
            f"Kích thước mặt nạ dự đoán {pred_mask.shape[:2]} không khớp nhãn tham chiếu {gt_mask.shape[:2]}."
        )

    pred_bool = pred_mask > 127
    gt_bool = gt_mask > 127

    tp = int(np.sum(pred_bool & gt_bool))
    fp = int(np.sum(pred_bool & (~gt_bool)))
    fn = int(np.sum((~pred_bool) & gt_bool))
    tn = int(np.sum((~pred_bool) & (~gt_bool)))
    total = tp + fp + fn + tn

    pixel_accuracy = ((tp + tn) / total * 100.0) if total > 0 else 0.0
    iou_den = tp + fp + fn
    iou = (tp / iou_den * 100.0) if iou_den > 0 else (100.0 if tp == 0 else 0.0)
    prec_den = tp + fp
    precision = (tp / prec_den * 100.0) if prec_den > 0 else 0.0
    rec_den = tp + fn
    recall = (tp / rec_den * 100.0) if rec_den > 0 else 0.0
    dice_den = 2 * tp + fp + fn
    dice_f1 = (2 * tp / dice_den * 100.0) if dice_den > 0 else 0.0

    return SegmentationMetrics(
        tp=tp,
        fp=fp,
        fn=fn,
        tn=tn,
        total_pixels=total,
        pixel_accuracy=round(pixel_accuracy, 4),
        iou=round(iou, 4),
        precision=round(precision, 4),
        recall=round(recall, 4),
        dice_f1=round(dice_f1, 4),
    )
