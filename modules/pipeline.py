# -*- coding: utf-8 -*-
"""Module điều phối toàn bộ quy trình tách và nhận biết màu đối tượng trong không gian HSV."""

from dataclasses import dataclass, field
import time
from typing import Dict, List, Optional, Tuple
import numpy as np

from modules.color_presets import HSVThresholdConfig, get_threshold_variants
from modules.color_space import create_hsv_mask_manual, rgb_to_hsv_manual
from modules.filters import add_gaussian_noise, add_salt_pepper_noise, median_filter_manual
from modules.metrics import SegmentationMetrics, evaluate_segmentation
from modules.morphology import clean_mask_morphology
from modules.object_detector import DetectedObject, detect_and_recognize_objects


@dataclass
class PipelineParams:
    """Tham số cấu hình cho một lượt chạy quy trình xử lý."""

    lower: Tuple[int, int, int]
    upper: Tuple[int, int, int]
    lower2: Optional[Tuple[int, int, int]] = None
    upper2: Optional[Tuple[int, int, int]] = None
    median_ksize: int = 5
    morph_op: str = "open_close"
    morph_ksize: int = 5
    morph_shape: str = "ellipse"
    morph_iterations: int = 1
    min_area: int = 150
    noise_type: str = "none"  # "none" | "salt_pepper" | "gaussian"
    noise_level: float = 0.02


@dataclass
class PipelineResult:
    """Kết quả trung gian và đầu ra cuối cùng của quy trình."""

    input_rgb: np.ndarray
    hsv_img: np.ndarray
    raw_mask: np.ndarray
    median_mask: np.ndarray
    morph_mask: np.ndarray
    final_mask: np.ndarray
    segmented_rgb: np.ndarray
    annotated_rgb: np.ndarray
    objects: List[DetectedObject] = field(default_factory=list)
    metrics_raw: Optional[SegmentationMetrics] = None
    metrics_median: Optional[SegmentationMetrics] = None
    metrics_final: Optional[SegmentationMetrics] = None
    elapsed_ms: float = 0.0


def _prepare_working_image(
    rgb_img: np.ndarray, noise_type: str = "none", noise_level: float = 0.02
) -> np.ndarray:
    """Áp dụng nhiễu thử nghiệm (nếu được bật) lên ảnh đầu vào."""
    if noise_type == "salt_pepper":
        return add_salt_pepper_noise(rgb_img, density=noise_level, seed=42)
    if noise_type == "gaussian":
        return add_gaussian_noise(rgb_img, sigma=noise_level, seed=42)
    return rgb_img


def run_hsv_pipeline(
    rgb_img: np.ndarray,
    params: PipelineParams,
    gt_mask: Optional[np.ndarray] = None,
) -> PipelineResult:
    """Thực thi trọn vẹn 6 bước của quy trình tách và nhận biết màu trong không gian HSV."""
    t0 = time.perf_counter()

    # Bước 1: Tạo nhiễu thử nghiệm (nếu có yêu cầu đánh giá khả năng chống nhiễu)
    working_rgb = _prepare_working_image(rgb_img, params.noise_type, params.noise_level)

    # Bước 2: Chuyển đổi RGB -> HSV bằng thuật toán tự cài đặt
    hsv_img = rgb_to_hsv_manual(working_rgb)

    # Bước 3: Xây dựng mặt nạ thô theo ngưỡng màu HSV
    raw_mask = create_hsv_mask_manual(
        hsv_img,
        lower=params.lower,
        upper=params.upper,
        lower2=params.lower2,
        upper2=params.upper2,
    )

    # Bước 4: Lọc trung vị trên mặt nạ nhị phân để khử nhiễu hạt muối tiêu
    if params.median_ksize > 1:
        median_mask = median_filter_manual(raw_mask, ksize=params.median_ksize)
    else:
        median_mask = raw_mask.copy()

    # Bước 5: Phép toán hình thái làm sạch mặt nạ (lấp lỗ hổng & xóa đốm nhỏ)
    morph_mask = clean_mask_morphology(
        median_mask,
        operation=params.morph_op,
        ksize=params.morph_ksize,
        shape=params.morph_shape,
        iterations=params.morph_iterations,
    )

    # Bước 6: Lọc vùng liên thông nhỏ, nhận biết màu và vẽ khung đối tượng
    final_mask, segmented_rgb, annotated_rgb, objects = detect_and_recognize_objects(
        working_rgb, hsv_img, morph_mask, min_area=params.min_area
    )

    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    # Đánh giá định lượng nếu có ảnh nhãn tham chiếu (Ground Truth)
    metrics_raw = evaluate_segmentation(raw_mask, gt_mask) if gt_mask is not None else None
    metrics_median = evaluate_segmentation(median_mask, gt_mask) if gt_mask is not None else None
    metrics_final = evaluate_segmentation(final_mask, gt_mask) if gt_mask is not None else None

    return PipelineResult(
        input_rgb=working_rgb,
        hsv_img=hsv_img,
        raw_mask=raw_mask,
        median_mask=median_mask,
        morph_mask=morph_mask,
        final_mask=final_mask,
        segmented_rgb=segmented_rgb,
        annotated_rgb=annotated_rgb,
        objects=objects,
        metrics_raw=metrics_raw,
        metrics_median=metrics_median,
        metrics_final=metrics_final,
        elapsed_ms=round(elapsed_ms, 2),
    )


def compare_threshold_variants(
    rgb_img: np.ndarray,
    color_key: str,
    gt_mask: Optional[np.ndarray] = None,
    median_ksize: int = 5,
    morph_op: str = "open_close",
    morph_ksize: int = 5,
    min_area: int = 150,
) -> Dict[str, Tuple[HSVThresholdConfig, PipelineResult]]:
    """Chạy so sánh kết quả trên 3 bộ ngưỡng HSV (Hẹp, Chuẩn, Rộng) cho cùng một ảnh."""
    variants = get_threshold_variants(color_key)
    comparison: Dict[str, Tuple[HSVThresholdConfig, PipelineResult]] = {}

    for key, cfg in variants.items():
        params = PipelineParams(
            lower=cfg.lower,
            upper=cfg.upper,
            lower2=cfg.lower2,
            upper2=cfg.upper2,
            median_ksize=median_ksize,
            morph_op=morph_op,
            morph_ksize=morph_ksize,
            min_area=min_area,
        )
        res = run_hsv_pipeline(rgb_img, params, gt_mask=gt_mask)
        comparison[key] = (cfg, res)

    return comparison


def run_multi_color_pipeline(
    rgb_img: np.ndarray,
    variant: str = "standard",
    gt_mask: Optional[np.ndarray] = None,
    median_ksize: int = 5,
    morph_op: str = "open_close",
    morph_ksize: int = 5,
    morph_shape: str = "ellipse",
    min_area: int = 150,
    noise_type: str = "none",
    noise_level: float = 0.02,
    color_keys: Tuple[str, ...] = ("red", "green", "blue", "yellow"),
) -> PipelineResult:
    """Tách đồng thời nhiều nhóm màu mục tiêu (Đỏ, Xanh lá, Xanh dương, Vàng) trên cùng ảnh."""
    t0 = time.perf_counter()
    working_rgb = _prepare_working_image(rgb_img, noise_type, noise_level)
    hsv_img = rgb_to_hsv_manual(working_rgb)

    h_img, w_img = working_rgb.shape[:2]
    raw_union = np.zeros((h_img, w_img), dtype=np.uint8)
    median_union = np.zeros((h_img, w_img), dtype=np.uint8)
    morph_union = np.zeros((h_img, w_img), dtype=np.uint8)

    for c_key in color_keys:
        cfg = get_threshold_variants(c_key)[variant]
        c_raw = create_hsv_mask_manual(
            hsv_img, lower=cfg.lower, upper=cfg.upper, lower2=cfg.lower2, upper2=cfg.upper2
        )
        c_med = median_filter_manual(c_raw, ksize=median_ksize) if median_ksize > 1 else c_raw.copy()
        c_morph = clean_mask_morphology(
            c_med, operation=morph_op, ksize=morph_ksize, shape=morph_shape, iterations=1
        )
        raw_union = np.maximum(raw_union, c_raw)
        median_union = np.maximum(median_union, c_med)
        morph_union = np.maximum(morph_union, c_morph)

    final_mask, segmented_rgb, annotated_rgb, objects = detect_and_recognize_objects(
        working_rgb, hsv_img, morph_union, min_area=min_area
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    return PipelineResult(
        input_rgb=working_rgb,
        hsv_img=hsv_img,
        raw_mask=raw_union,
        median_mask=median_union,
        morph_mask=morph_union,
        final_mask=final_mask,
        segmented_rgb=segmented_rgb,
        annotated_rgb=annotated_rgb,
        objects=objects,
        metrics_raw=evaluate_segmentation(raw_union, gt_mask) if gt_mask is not None else None,
        metrics_median=evaluate_segmentation(median_union, gt_mask) if gt_mask is not None else None,
        metrics_final=evaluate_segmentation(final_mask, gt_mask) if gt_mask is not None else None,
        elapsed_ms=round(elapsed_ms, 2),
    )
