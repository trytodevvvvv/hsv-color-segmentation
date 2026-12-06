# -*- coding: utf-8 -*-
"""Module tự cài đặt chuyển đổi không gian màu RGB <-> HSV và tạo mặt nạ theo ngưỡng HSV."""

from typing import Optional, Tuple
import numpy as np


def rgb_to_hsv_manual(rgb_img: np.ndarray) -> np.ndarray:
    """Tự cài đặt chuyển đổi ảnh RGB (uint8) sang không gian màu HSV (uint8).

    Quy ước thang 8-bit chuẩn OpenCV:
    - H (Hue): [0, 179] tương ứng với góc sắc độ [0, 360) độ chia 2.
    - S (Saturation): [0, 255] tương ứng với độ bão hòa [0, 1] * 255.
    - V (Value): [0, 255] tương ứng với cường độ sáng max(R, G, B).
    """
    if rgb_img.ndim != 3 or rgb_img.shape[2] != 3:
        raise ValueError("Ảnh đầu vào phải có kích thước (H, W, 3) theo hệ RGB.")

    rgb_norm = rgb_img.astype(np.float64) / 255.0
    r = rgb_norm[:, :, 0]
    g = rgb_norm[:, :, 1]
    b = rgb_norm[:, :, 2]

    c_max = np.maximum(np.maximum(r, g), b)
    c_min = np.minimum(np.minimum(r, g), b)
    delta = c_max - c_min

    # Kênh V (Value)
    v = c_max

    # Kênh S (Saturation): S = delta / c_max khi c_max > 0, ngược lại S = 0
    s = np.zeros_like(c_max)
    nonzero_max = c_max > 0.0
    s[nonzero_max] = delta[nonzero_max] / c_max[nonzero_max]

    # Kênh H (Hue) theo độ [0, 360)
    h_deg = np.zeros_like(c_max)
    nonzero_delta = delta > 1e-12

    mask_r = nonzero_delta & (c_max == r)
    mask_g = nonzero_delta & (c_max == g) & (~mask_r)
    mask_b = nonzero_delta & (~mask_r) & (~mask_g)

    h_deg[mask_r] = 60.0 * (((g[mask_r] - b[mask_r]) / delta[mask_r]) % 6.0)
    h_deg[mask_g] = 60.0 * (((b[mask_g] - r[mask_g]) / delta[mask_g]) + 2.0)
    h_deg[mask_b] = 60.0 * (((r[mask_b] - g[mask_b]) / delta[mask_b]) + 4.0)

    # Đưa giá trị âm (nếu có do sai số dấu phẩy động) về [0, 360)
    h_deg = np.mod(h_deg, 360.0)

    # Quy đổi sang thang 8-bit: H in [0, 179], S in [0, 255], V in [0, 255]
    h_u8 = np.round(h_deg / 2.0).astype(np.int32)
    h_u8 = np.where(h_u8 >= 180, 0, h_u8).astype(np.uint8)
    s_u8 = np.clip(np.round(s * 255.0), 0, 255).astype(np.uint8)
    v_u8 = np.clip(np.round(v * 255.0), 0, 255).astype(np.uint8)

    return np.stack([h_u8, s_u8, v_u8], axis=-1)


def hsv_to_rgb_manual(hsv_img: np.ndarray) -> np.ndarray:
    """Chuyển đổi ngược ảnh HSV (uint8: H[0..179], S[0..255], V[0..255]) sang RGB (uint8)."""
    if hsv_img.ndim != 3 or hsv_img.shape[2] != 3:
        raise ValueError("Ảnh HSV phải có kích thước (H, W, 3).")

    h_deg = hsv_img[:, :, 0].astype(np.float64) * 2.0
    s = hsv_img[:, :, 1].astype(np.float64) / 255.0
    v = hsv_img[:, :, 2].astype(np.float64) / 255.0

    c = v * s
    h_sector = h_deg / 60.0
    x = c * (1.0 - np.abs(np.mod(h_sector, 2.0) - 1.0))
    m = v - c

    r1 = np.zeros_like(h_deg)
    g1 = np.zeros_like(h_deg)
    b1 = np.zeros_like(h_deg)

    s0 = (h_sector >= 0) & (h_sector < 1)
    s1 = (h_sector >= 1) & (h_sector < 2)
    s2 = (h_sector >= 2) & (h_sector < 3)
    s3 = (h_sector >= 3) & (h_sector < 4)
    s4 = (h_sector >= 4) & (h_sector < 5)
    s5 = (h_sector >= 5) & (h_sector < 6)

    r1[s0], g1[s0], b1[s0] = c[s0], x[s0], 0.0
    r1[s1], g1[s1], b1[s1] = x[s1], c[s1], 0.0
    r1[s2], g1[s2], b1[s2] = 0.0, c[s2], x[s2]
    r1[s3], g1[s3], b1[s3] = 0.0, x[s3], c[s3]
    r1[s4], g1[s4], b1[s4] = x[s4], 0.0, c[s4]
    r1[s5], g1[s5], b1[s5] = c[s5], 0.0, x[s5]

    rgb = np.stack([r1 + m, g1 + m, b1 + m], axis=-1)
    return np.clip(np.round(rgb * 255.0), 0, 255).astype(np.uint8)


def create_hsv_mask_manual(
    hsv_img: np.ndarray,
    lower: Tuple[int, int, int],
    upper: Tuple[int, int, int],
    lower2: Optional[Tuple[int, int, int]] = None,
    upper2: Optional[Tuple[int, int, int]] = None,
) -> np.ndarray:
    """Tự cài đặt tạo mặt nạ nhị phân (0/255) từ ảnh HSV theo ngưỡng [lower, upper].

    Hỗ trợ thêm dải thứ hai (lower2, upper2) để xử lý vùng màu Đỏ nằm ở hai đầu thang Hue
    (ví dụ [0..10] và [170..179]).
    """
    h = hsv_img[:, :, 0]
    s = hsv_img[:, :, 1]
    v = hsv_img[:, :, 2]

    cond1 = (
        (h >= lower[0]) & (h <= upper[0])
        & (s >= lower[1]) & (s <= upper[1])
        & (v >= lower[2]) & (v <= upper[2])
    )

    if lower2 is not None and upper2 is not None:
        cond2 = (
            (h >= lower2[0]) & (h <= upper2[0])
            & (s >= lower2[1]) & (s <= upper2[1])
            & (v >= lower2[2]) & (v <= upper2[2])
        )
        combined = cond1 | cond2
    else:
        combined = cond1

    return np.where(combined, 255, 0).astype(np.uint8)
