# -*- coding: utf-8 -*-
"""Module tự cài đặt bộ lọc trung vị 2D và các hàm bổ sung nhiễu phục vụ thực nghiệm."""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def median_filter_manual(img: np.ndarray, ksize: int = 5) -> np.ndarray:
    """Tự cài đặt bộ lọc trung vị 2D bằng cửa sổ trượt kích thước ksize x ksize.

    Nguyên lý:
    - Mở rộng biên ảnh bằng sao chép giá trị biên (edge padding) với bán kính pad = ksize // 2.
    - Trích xuất cửa sổ lân cận ksize x ksize tại mỗi điểm ảnh.
    - Sắp xếp các phần tử trong cửa sổ tăng dần và lấy phần tử chính giữa (rank k*k//2).
    """
    if ksize <= 1:
        return img.copy()
    if ksize % 2 == 0:
        raise ValueError("Kích thước cửa sổ lọc trung vị (ksize) phải là số lẻ dương.")

    pad = ksize // 2
    mid_idx = (ksize * ksize) // 2

    if img.ndim == 2:
        padded = np.pad(img, ((pad, pad), (pad, pad)), mode="edge")
        windows = sliding_window_view(padded, (ksize, ksize))
        flat = windows.reshape(img.shape[0], img.shape[1], ksize * ksize)
        sorted_vals = np.sort(flat, axis=-1)
        return sorted_vals[:, :, mid_idx].astype(img.dtype)

    if img.ndim == 3:
        channels = [median_filter_manual(img[:, :, c], ksize=ksize) for c in range(img.shape[2])]
        return np.stack(channels, axis=-1)

    raise ValueError("Chỉ hỗ trợ ảnh 2D hoặc 3D.")


def add_salt_pepper_noise(rgb_img: np.ndarray, density: float = 0.02, seed: int = 42) -> np.ndarray:
    """Thêm nhiễu muối tiêu (Salt & Pepper) với tỷ lệ mật độ density vào ảnh RGB."""
    if density <= 0.0:
        return rgb_img.copy()

    rng = np.random.default_rng(seed)
    noisy = rgb_img.copy()
    h, w = rgb_img.shape[:2]
    rand_map = rng.random((h, w))

    salt_mask = rand_map < (density / 2.0)
    pepper_mask = (rand_map >= (density / 2.0)) & (rand_map < density)

    noisy[salt_mask] = 255
    noisy[pepper_mask] = 0
    return noisy


def add_gaussian_noise(rgb_img: np.ndarray, sigma: float = 12.0, seed: int = 42) -> np.ndarray:
    """Thêm nhiễu cộng Gaussian với độ lệch chuẩn sigma vào ảnh RGB."""
    if sigma <= 0.0:
        return rgb_img.copy()

    rng = np.random.default_rng(seed)
    noise = rng.normal(0.0, sigma, size=rgb_img.shape)
    noisy = np.clip(rgb_img.astype(np.float64) + noise, 0.0, 255.0)
    return np.round(noisy).astype(np.uint8)
