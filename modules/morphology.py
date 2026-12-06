# -*- coding: utf-8 -*-
"""Module tự cài đặt các phép toán hình thái học nhị phân (Co, Giãn, Mở, Đóng)."""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def build_structuring_element(ksize: int = 5, shape: str = "ellipse") -> np.ndarray:
    """Tạo phần tử cấu trúc (Structuring Element) nhị phân kích thước ksize x ksize."""
    if ksize < 1 or ksize % 2 == 0:
        raise ValueError("Kích thước kernel hình thái phải là số lẻ dương (>= 1).")

    if shape == "rect" or ksize == 1:
        return np.ones((ksize, ksize), dtype=bool)

    if shape == "cross":
        se = np.zeros((ksize, ksize), dtype=bool)
        mid = ksize // 2
        se[mid, :] = True
        se[:, mid] = True
        return se

    if shape == "ellipse":
        r = ksize // 2
        yy, xx = np.ogrid[-r : r + 1, -r : r + 1]
        # Đường tròn/ellipse chuẩn: (x/r)^2 + (y/r)^2 <= 1
        return ((xx * xx + yy * yy) <= (r * r + 0.25))

    raise ValueError(f"Không hỗ trợ dạng phần tử cấu trúc: {shape}")


def erode_manual(mask: np.ndarray, ksize: int = 5, shape: str = "ellipse", iterations: int = 1) -> np.ndarray:
    """Tự cài đặt phép Co (Erosion) trên mặt nạ nhị phân 0/255.

    Điểm ảnh đầu ra bằng 255 khi và chỉ khi toàn bộ các điểm thuộc phần tử cấu trúc B
    nằm trọn trong vùng tiền cảnh (giá trị 255).
    """
    if ksize <= 1 or iterations <= 0:
        return mask.copy()

    se = build_structuring_element(ksize, shape=shape)
    pad = ksize // 2
    out = (mask > 0).astype(np.uint8)

    for _ in range(iterations):
        padded = np.pad(out, ((pad, pad), (pad, pad)), mode="constant", constant_values=1)
        windows = sliding_window_view(padded, (ksize, ksize))
        # Khi toàn bộ vị trí True trong SE đều có giá trị 1 => min trên tập đó là 1
        eroded = np.all(windows[:, :, se] == 1, axis=-1)
        out = eroded.astype(np.uint8)

    return (out * 255).astype(np.uint8)


def dilate_manual(mask: np.ndarray, ksize: int = 5, shape: str = "ellipse", iterations: int = 1) -> np.ndarray:
    """Tự cài đặt phép Giãn (Dilation) trên mặt nạ nhị phân 0/255.

    Điểm ảnh đầu ra bằng 255 khi tồn tại ít nhất một điểm thuộc phần tử cấu trúc B
    giao với vùng tiền cảnh (giá trị 255).
    """
    if ksize <= 1 or iterations <= 0:
        return mask.copy()

    se = build_structuring_element(ksize, shape=shape)
    pad = ksize // 2
    out = (mask > 0).astype(np.uint8)

    for _ in range(iterations):
        padded = np.pad(out, ((pad, pad), (pad, pad)), mode="constant", constant_values=0)
        windows = sliding_window_view(padded, (ksize, ksize))
        dilated = np.any(windows[:, :, se] == 1, axis=-1)
        out = dilated.astype(np.uint8)

    return (out * 255).astype(np.uint8)


def opening_manual(mask: np.ndarray, ksize: int = 5, shape: str = "ellipse", iterations: int = 1) -> np.ndarray:
    """Phép Mở hình thái (Opening = Co trước, Giãn sau): loại bỏ đốm nhiễu sáng nhỏ bên ngoài."""
    temp = erode_manual(mask, ksize=ksize, shape=shape, iterations=iterations)
    return dilate_manual(temp, ksize=ksize, shape=shape, iterations=iterations)


def closing_manual(mask: np.ndarray, ksize: int = 5, shape: str = "ellipse", iterations: int = 1) -> np.ndarray:
    """Phép Đóng hình thái (Closing = Giãn trước, Co sau): lấp đầy lỗ khuyết tối bên trong đối tượng."""
    temp = dilate_manual(mask, ksize=ksize, shape=shape, iterations=iterations)
    return erode_manual(temp, ksize=ksize, shape=shape, iterations=iterations)


def clean_mask_morphology(
    mask: np.ndarray,
    operation: str = "open_close",
    ksize: int = 5,
    shape: str = "ellipse",
    iterations: int = 1,
) -> np.ndarray:
    """Áp dụng phép toán hình thái làm sạch mặt nạ theo chế độ được chọn."""
    if operation == "none" or ksize <= 1 or iterations <= 0:
        return mask.copy()
    if operation == "erode":
        return erode_manual(mask, ksize=ksize, shape=shape, iterations=iterations)
    if operation == "dilate":
        return dilate_manual(mask, ksize=ksize, shape=shape, iterations=iterations)
    if operation == "open":
        return opening_manual(mask, ksize=ksize, shape=shape, iterations=iterations)
    if operation == "close":
        return closing_manual(mask, ksize=ksize, shape=shape, iterations=iterations)
    if operation == "open_close":
        opened = opening_manual(mask, ksize=ksize, shape=shape, iterations=iterations)
        return closing_manual(opened, ksize=ksize, shape=shape, iterations=iterations)
    if operation == "close_open":
        closed = closing_manual(mask, ksize=ksize, shape=shape, iterations=iterations)
        return opening_manual(closed, ksize=ksize, shape=shape, iterations=iterations)

    raise ValueError(f"Chế độ hình thái học không hợp lệ: {operation}")
