# -*- coding: utf-8 -*-
"""Module đọc và ghi ảnh hỗ trợ đường dẫn tiếng Việt có dấu trên Windows."""

import os
import cv2
import numpy as np


def load_image_rgb(path: str) -> np.ndarray:
    """Đọc ảnh từ đường dẫn (hỗ trợ Unicode) và trả về mảng RGB uint8 kích thước (H, W, 3)."""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Không tìm thấy tệp ảnh: {path}")

    raw_bytes = np.fromfile(path, dtype=np.uint8)
    bgr = cv2.imdecode(raw_bytes, cv2.IMREAD_UNCHANGED)
    if bgr is None:
        raise ValueError(f"Không thể giải mã tệp ảnh: {path}")

    if bgr.ndim == 2:
        rgb = np.stack([bgr, bgr, bgr], axis=-1)
    elif bgr.shape[2] == 4:
        rgb = bgr[:, :, [2, 1, 0]]
    else:
        rgb = bgr[:, :, ::-1]
    return np.ascontiguousarray(rgb, dtype=np.uint8)


def load_mask(path: str, threshold: int = 127) -> np.ndarray:
    """Đọc ảnh nhãn tham chiếu (ground truth mask) và chuẩn hóa về nhị phân 0 / 255."""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Không tìm thấy tệp mặt nạ: {path}")

    raw_bytes = np.fromfile(path, dtype=np.uint8)
    gray = cv2.imdecode(raw_bytes, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise ValueError(f"Không thể giải mã tệp mặt nạ: {path}")

    binary = np.where(gray > threshold, 255, 0).astype(np.uint8)
    return binary


def save_image_rgb(path: str, rgb_img: np.ndarray) -> None:
    """Lưu ảnh RGB hoặc ảnh mức xám/nhị phân ra tệp hỗ trợ đường dẫn Unicode."""
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)

    ext = os.path.splitext(path)[1].lower() or ".png"
    if rgb_img.ndim == 3 and rgb_img.shape[2] == 3:
        img_to_encode = rgb_img[:, :, ::-1]
    else:
        img_to_encode = rgb_img

    ok, buf = cv2.imencode(ext, img_to_encode)
    if not ok:
        raise IOError(f"Không thể mã hóa ảnh để lưu tại: {path}")
    buf.tofile(path)
