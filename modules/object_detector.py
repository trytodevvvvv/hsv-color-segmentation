# -*- coding: utf-8 -*-
"""Module tách vùng đối tượng liên thông, nhận biết màu sắc chủ đạo và vẽ kết quả trực quan."""

from dataclasses import dataclass
from typing import List, Tuple
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from modules.color_presets import classify_hsv_color_name


@dataclass
class DetectedObject:
    """Thông tin đối tượng đã tách và nhận biết màu."""

    object_id: int
    bbox: Tuple[int, int, int, int]  # (x, y, w, h)
    area: int
    area_ratio: float
    centroid: Tuple[float, float]
    mean_h: float
    mean_s: float
    mean_v: float
    color_label: str


def circular_mean_hue(h_values: np.ndarray) -> float:
    """Tính trung bình vòng tròn cho góc sắc độ Hue (thang 0..179 tương ứng 0..360 độ).

    Tránh lỗi cộng trung bình đại số ở vùng màu đỏ nằm hai đầu [0..10] và [170..179].
    """
    if h_values.size == 0:
        return 0.0
    angles_rad = (h_values.astype(np.float64) * 2.0) * (np.pi / 180.0)
    sin_sum = float(np.mean(np.sin(angles_rad)))
    cos_sum = float(np.mean(np.cos(angles_rad)))
    mean_angle = np.arctan2(sin_sum, cos_sum)
    if mean_angle < 0:
        mean_angle += 2.0 * np.pi
    mean_deg = mean_angle * (180.0 / np.pi)
    return float((mean_deg / 2.0) % 180.0)


def filter_small_components(mask: np.ndarray, min_area: int = 150) -> np.ndarray:
    """Loại bỏ các thành phần liên thông có diện tích nhỏ hơn ngưỡng min_area."""
    binary = (mask > 127).astype(np.uint8)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    filtered = np.zeros_like(mask, dtype=np.uint8)
    for lbl in range(1, num_labels):
        if int(stats[lbl, cv2.CC_STAT_AREA]) >= min_area:
            filtered[labels == lbl] = 255
    return filtered


def detect_and_recognize_objects(
    rgb_img: np.ndarray,
    hsv_img: np.ndarray,
    clean_mask: np.ndarray,
    min_area: int = 150,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[DetectedObject]]:
    """Phân tích thành phần liên thông, nhận biết màu đối tượng và vẽ ảnh trực quan.

    Trả về:
    - final_mask: Mặt nạ sau khi loại bỏ nhiễu vùng nhỏ (< min_area).
    - segmented_rgb: Ảnh đối tượng tách nền (nền ngoài tô đen).
    - annotated_rgb: Ảnh gốc được vẽ viền bao, tâm và nhãn màu tiếng Việt rõ nét.
    - objects: Danh sách thông tin từng đối tượng.
    """
    h_img, w_img = clean_mask.shape[:2]
    total_px = h_img * w_img
    binary = (clean_mask > 127).astype(np.uint8)
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary, connectivity=8)

    final_mask = np.zeros_like(clean_mask, dtype=np.uint8)
    objects: List[DetectedObject] = []

    obj_idx = 0
    for lbl in range(1, num_labels):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if area < min_area:
            continue

        obj_idx += 1
        comp_mask = labels == lbl
        final_mask[comp_mask] = 255

        x = int(stats[lbl, cv2.CC_STAT_LEFT])
        y = int(stats[lbl, cv2.CC_STAT_TOP])
        w = int(stats[lbl, cv2.CC_STAT_WIDTH])
        h = int(stats[lbl, cv2.CC_STAT_HEIGHT])
        cx, cy = float(centroids[lbl][0]), float(centroids[lbl][1])

        h_vals = hsv_img[:, :, 0][comp_mask]
        s_vals = hsv_img[:, :, 1][comp_mask]
        v_vals = hsv_img[:, :, 2][comp_mask]

        m_h = circular_mean_hue(h_vals)
        m_s = float(np.mean(s_vals))
        m_v = float(np.mean(v_vals))
        label = classify_hsv_color_name(m_h, m_s, m_v)

        objects.append(
            DetectedObject(
                object_id=obj_idx,
                bbox=(x, y, w, h),
                area=area,
                area_ratio=round(area / total_px * 100.0, 2),
                centroid=(round(cx, 1), round(cy, 1)),
                mean_h=round(m_h, 1),
                mean_s=round(m_s, 1),
                mean_v=round(m_v, 1),
                color_label=label,
            )
        )

    # Tạo ảnh đối tượng tách nền
    segmented_rgb = np.zeros_like(rgb_img, dtype=np.uint8)
    fg_bool = final_mask > 127
    segmented_rgb[fg_bool] = rgb_img[fg_bool]

    # Tạo ảnh kết quả nhận biết có vẽ viền đường bao + khung chữ nhật + nhãn tiếng Việt
    annotated_bgr = rgb_img[:, :, ::-1].copy()
    contours, _ = cv2.findContours((final_mask > 127).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(annotated_bgr, contours, -1, (0, 255, 180), 2)

    for obj in objects:
        x, y, w, h = obj.bbox
        cx, cy = int(round(obj.centroid[0])), int(round(obj.centroid[1]))
        cv2.rectangle(annotated_bgr, (x, y), (x + w, y + h), (0, 220, 255), 2)
        cv2.circle(annotated_bgr, (cx, cy), 4, (255, 60, 60), -1)

    annotated_rgb = annotated_bgr[:, :, ::-1].copy()
    pil_img = Image.fromarray(annotated_rgb)
    draw = ImageDraw.Draw(pil_img)

    try:
        font = ImageFont.truetype("arial.ttf", max(14, int(min(h_img, w_img) * 0.032)))
    except Exception:
        font = ImageFont.load_default()

    for obj in objects:
        x, y, w, h = obj.bbox
        tag_text = f"#{obj.object_id}: {obj.color_label} ({obj.area} px)"
        bbox_txt = draw.textbbox((0, 0), tag_text, font=font)
        tw = bbox_txt[2] - bbox_txt[0]
        th = bbox_txt[3] - bbox_txt[1]
        ty = max(4, y - th - 8)
        tx = min(max(4, x), max(4, w_img - tw - 10))
        draw.rectangle([tx - 3, ty - 2, tx + tw + 5, ty + th + 4], fill=(20, 25, 35))
        draw.text((tx + 1, ty), tag_text, fill=(255, 235, 80), font=font)

    return final_mask, segmented_rgb, np.array(pil_img, dtype=np.uint8), objects
