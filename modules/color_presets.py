# -*- coding: utf-8 -*-
"""Module định nghĩa các dải ngưỡng màu HSV chuẩn và 3 mức ngưỡng so sánh (Hẹp / Chuẩn / Rộng)."""

from dataclasses import dataclass
from typing import Dict, Optional, Tuple


@dataclass(frozen=True)
class HSVThresholdConfig:
    """Cấu hình ngưỡng màu trong không gian HSV (H: 0..179, S: 0..255, V: 0..255)."""

    color_key: str
    display_name: str
    variant_name: str
    lower: Tuple[int, int, int]
    upper: Tuple[int, int, int]
    lower2: Optional[Tuple[int, int, int]] = None
    upper2: Optional[Tuple[int, int, int]] = None


# Bộ ngưỡng màu chuẩn (mặc định tối ưu cho từng màu mục tiêu)
STANDARD_PRESETS: Dict[str, HSVThresholdConfig] = {
    "red": HSVThresholdConfig(
        color_key="red",
        display_name="Màu Đỏ (Red)",
        variant_name="Ngưỡng chuẩn",
        lower=(0, 80, 50),
        upper=(12, 255, 255),
        lower2=(166, 80, 50),
        upper2=(179, 255, 255),
    ),
    "green": HSVThresholdConfig(
        color_key="green",
        display_name="Màu Xanh lá (Green)",
        variant_name="Ngưỡng chuẩn",
        lower=(38, 70, 50),
        upper=(82, 255, 255),
    ),
    "blue": HSVThresholdConfig(
        color_key="blue",
        display_name="Màu Xanh dương (Blue)",
        variant_name="Ngưỡng chuẩn",
        lower=(100, 105, 55),
        upper=(128, 255, 255),
    ),
    "yellow": HSVThresholdConfig(
        color_key="yellow",
        display_name="Màu Vàng (Yellow)",
        variant_name="Ngưỡng chuẩn",
        lower=(20, 85, 70),
        upper=(34, 255, 255),
    ),
    "orange": HSVThresholdConfig(
        color_key="orange",
        display_name="Màu Cam (Orange)",
        variant_name="Ngưỡng chuẩn",
        lower=(10, 100, 70),
        upper=(22, 255, 255),
    ),
}


def get_threshold_variants(color_key: str) -> Dict[str, HSVThresholdConfig]:
    """Trả về 3 bộ ngưỡng (Hẹp, Chuẩn, Rộng) cho cùng một màu mục tiêu để so sánh."""
    variants: Dict[str, Dict[str, HSVThresholdConfig]] = {
        "red": {
            "strict": HSVThresholdConfig(
                color_key="red",
                display_name="Màu Đỏ (Red)",
                variant_name="Ngưỡng hẹp (Strict)",
                lower=(0, 175, 130),
                upper=(6, 255, 255),
                lower2=(174, 175, 130),
                upper2=(179, 255, 255),
            ),
            "standard": STANDARD_PRESETS["red"],
            "wide": HSVThresholdConfig(
                color_key="red",
                display_name="Màu Đỏ (Red)",
                variant_name="Ngưỡng rộng (Wide)",
                lower=(0, 40, 25),
                upper=(20, 255, 255),
                lower2=(158, 40, 25),
                upper2=(179, 255, 255),
            ),
        },
        "green": {
            "strict": HSVThresholdConfig(
                color_key="green",
                display_name="Màu Xanh lá (Green)",
                variant_name="Ngưỡng hẹp (Strict)",
                lower=(50, 165, 125),
                upper=(70, 255, 255),
            ),
            "standard": STANDARD_PRESETS["green"],
            "wide": HSVThresholdConfig(
                color_key="green",
                display_name="Màu Xanh lá (Green)",
                variant_name="Ngưỡng rộng (Wide)",
                lower=(26, 35, 25),
                upper=(95, 255, 255),
            ),
        },
        "blue": {
            "strict": HSVThresholdConfig(
                color_key="blue",
                display_name="Màu Xanh dương (Blue)",
                variant_name="Ngưỡng hẹp (Strict)",
                lower=(105, 170, 130),
                upper=(118, 255, 255),
            ),
            "standard": STANDARD_PRESETS["blue"],
            "wide": HSVThresholdConfig(
                color_key="blue",
                display_name="Màu Xanh dương (Blue)",
                variant_name="Ngưỡng rộng (Wide)",
                lower=(88, 35, 25),
                upper=(142, 255, 255),
            ),
        },
        "yellow": {
            "strict": HSVThresholdConfig(
                color_key="yellow",
                display_name="Màu Vàng (Yellow)",
                variant_name="Ngưỡng hẹp (Strict)",
                lower=(24, 175, 145),
                upper=(30, 255, 255),
            ),
            "standard": STANDARD_PRESETS["yellow"],
            "wide": HSVThresholdConfig(
                color_key="yellow",
                display_name="Màu Vàng (Yellow)",
                variant_name="Ngưỡng rộng (Wide)",
                lower=(14, 40, 35),
                upper=(40, 255, 255),
            ),
        },
        "orange": {
            "strict": HSVThresholdConfig(
                color_key="orange",
                display_name="Màu Cam (Orange)",
                variant_name="Ngưỡng hẹp (Strict)",
                lower=(12, 150, 110),
                upper=(19, 255, 255),
            ),
            "standard": STANDARD_PRESETS["orange"],
            "wide": HSVThresholdConfig(
                color_key="orange",
                display_name="Màu Cam (Orange)",
                variant_name="Ngưỡng rộng (Wide)",
                lower=(6, 50, 40),
                upper=(26, 255, 255),
            ),
        },
    }
    if color_key not in variants:
        raise ValueError(f"Không hỗ trợ preset cho màu: {color_key}")
    return variants[color_key]


def classify_hsv_color_name(h_val: float, s_val: float, v_val: float) -> str:
    """Nhận biết tên màu từ giá trị trung bình (H, S, V) theo thang 8-bit."""
    if v_val < 40:
        return "Đen (Black)"
    if s_val < 35:
        return "Trắng / Xám (White/Gray)"

    # Hue trong [0, 179]
    if h_val < 10 or h_val >= 166:
        return "Đỏ (Red)"
    if 10 <= h_val < 20:
        return "Cam (Orange)"
    if 20 <= h_val < 35:
        return "Vàng (Yellow)"
    if 35 <= h_val < 85:
        return "Xanh lá (Green)"
    if 85 <= h_val < 98:
        return "Xanh ngọc (Cyan)"
    if 98 <= h_val < 132:
        return "Xanh dương (Blue)"
    if 132 <= h_val < 166:
        return "Tím / Hồng (Purple/Magenta)"
    return "Không xác định"
