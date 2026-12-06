# -*- coding: utf-8 -*-
"""Tạo bộ ảnh thực nghiệm đa dạng cùng mặt nạ nhãn tham chiếu (Ground Truth) chuẩn xác từng pixel."""

import os
import sys
import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from modules.image_io import save_image_rgb
from modules.filters import add_salt_pepper_noise


def _hsv_pixel_to_rgb(h_deg: np.ndarray, s: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Chuyển mảng H(0..360), S(0..1), V(0..1) sang RGB uint8 để tạo ảnh tự nhiên."""
    c = v * s
    hp = np.mod(h_deg, 360.0) / 60.0
    x = c * (1.0 - np.abs(np.mod(hp, 2.0) - 1.0))
    m = v - c
    r = np.zeros_like(hp)
    g = np.zeros_like(hp)
    b = np.zeros_like(hp)
    for k, (rc, gc, bc) in enumerate([
        (c, x, 0), (x, c, 0), (0, c, x), (0, x, c), (x, 0, c), (c, 0, x)
    ]):
        idx = (hp >= k) & (hp < k + 1)
        r[idx] = rc[idx] if isinstance(rc, np.ndarray) else 0.0
        g[idx] = gc[idx] if isinstance(gc, np.ndarray) else 0.0
        b[idx] = bc[idx] if isinstance(bc, np.ndarray) else 0.0
    rgb = np.stack([r + m, g + m, b + m], axis=-1)
    return np.clip(np.round(rgb * 255.0), 0, 255).astype(np.uint8)


def make_scene_01_red_sign(rng: np.random.Generator, h: int = 400, w: int = 560):
    """Ảnh 01: Biển báo màu Đỏ trên nền phố trời xanh + cây cối + xe màu cam (gây nhiễu gần đỏ)."""
    yy, xx = np.mgrid[0:h, 0:w]
    img = np.zeros((h, w, 3), dtype=np.uint8)

    # Bầu trời xanh nhạt chuyển sắc (S vừa phải ~0.24-0.30 để ngưỡng chuẩn không bắt nhầm)
    sky_mask = yy < 230
    sky_t = np.clip(yy / 230.0, 0, 1)
    img[:, :, 0] = np.round(170 + 35 * sky_t).astype(np.uint8)
    img[:, :, 1] = np.round(205 + 28 * sky_t).astype(np.uint8)
    img[:, :, 2] = np.round(240 - 5 * sky_t).astype(np.uint8)

    # Mặt đường nhựa xám có vân hạt (y >= 230)
    road_tex = rng.normal(0, 7, (h, w))
    road_val = np.clip(95 + (yy - 230) * 0.15 + road_tex, 65, 145).astype(np.uint8)
    img[~sky_mask, 0] = road_val[~sky_mask]
    img[~sky_mask, 1] = road_val[~sky_mask]
    img[~sky_mask, 2] = np.clip(road_val[~sky_mask].astype(np.int16) + 5, 0, 255).astype(np.uint8)

    # Tòa nhà màu be/nâu nhạt bên trái (gây nhiễu nhẹ nếu ngưỡng rộng)
    bldg = (xx >= 20) & (xx <= 145) & (yy >= 75) & (yy <= 245)
    img[bldg] = [192, 162, 138]

    # Tán cây xanh mờ bên phải
    tree = ((xx - 470) ** 2 + (yy - 165) ** 2) <= 72 ** 2
    img[tree] = [62, 125, 68]

    # Vật thể gây nhiễu màu cam-nâu ở góc phải dưới
    dist_box = (xx >= 400) & (xx <= 515) & (yy >= 265) & (yy <= 345)
    img[dist_box] = [215, 118, 45]

    # Cột biển báo xám kim loại
    pole = (xx >= 272) & (xx <= 288) & (yy >= 185) & (yy <= 370)
    img[pole] = [125, 130, 136]

    # Biển báo cấm hình tròn màu Đỏ (tâm (280, 145), bán kính R=85) + thanh ngang trắng giữa
    cx, cy, rad = 280, 145, 85
    dist2 = (xx - cx) ** 2 + (yy - cy) ** 2
    sign_circle = dist2 <= rad ** 2
    inner_bar = (np.abs(xx - cx) <= 52) & (np.abs(yy - cy) <= 13)
    target_mask = sign_circle & (~inner_bar)

    # Tô màu đỏ có chuyển sắc ánh sáng (góc trên trái sáng bóng, rìa dưới phải hơi tối)
    light = 0.85 - 0.28 * ((xx - cx) / rad) - 0.28 * ((yy - cy) / rad)
    h_arr = np.full((h, w), 357.0) + 10.0 * ((xx - cx) / rad) + rng.normal(0, 2.2, (h, w))
    s_arr = np.clip(0.82 - 0.25 * np.exp(-((xx - 245) ** 2 + (yy - 105) ** 2) / 1600.0), 0.45, 0.96)
    v_arr = np.clip(0.86 * light, 0.34, 0.98)
    red_rgb = _hsv_pixel_to_rgb(h_arr, s_arr, v_arr)

    img[sign_circle] = [242, 242, 242]  # thanh trắng ở giữa
    img[target_mask] = red_rgb[target_mask]

    # Thêm nhiễu muối tiêu nhẹ 1.8% để kiểm chứng lọc trung vị + hình thái học
    img_noisy = add_salt_pepper_noise(img, density=0.018, seed=101)
    gt_mask = np.where(target_mask, 255, 0).astype(np.uint8)
    return img_noisy, gt_mask


def make_scene_02_red_apple(rng: np.random.Generator, h: int = 400, w: int = 560):
    """Ảnh 02: Quả táo Đỏ trên mặt bàn gỗ ấm (có vùng chói sáng, bóng râm và nhiễu gỗ cam/nâu)."""
    yy, xx = np.mgrid[0:h, 0:w]
    # Nền tường xám kem + bàn gỗ vàng nâu ấm
    img = np.zeros((h, w, 3), dtype=np.uint8)
    wall = yy < 175
    img[wall] = [225, 220, 212]
    wood_wave = 10.0 * np.sin(xx * 0.04 + 2.0 * np.sin(yy * 0.08)) + rng.normal(0, 4, (h, w))
    img[~wall, 0] = np.clip(175 + wood_wave[~wall], 125, 215).astype(np.uint8)
    img[~wall, 1] = np.clip(122 + 0.7 * wood_wave[~wall], 85, 165).astype(np.uint8)
    img[~wall, 2] = np.clip(78 + 0.5 * wood_wave[~wall], 50, 115).astype(np.uint8)

    # Quả cam gây nhiễu phía bên phải
    orange_c = ((xx - 455) ** 2 + (yy - 245) ** 2) <= 46 ** 2
    oh = np.full((h, w), 26.0)
    os_ = np.full((h, w), 0.85)
    ov = np.clip(0.92 - 0.25 * ((xx - 435) / 50.0 + (yy - 225) / 50.0) * 0.4, 0.45, 0.96)
    img[orange_c] = _hsv_pixel_to_rgb(oh, os_, ov)[orange_c]

    # Quả táo đỏ (hình elip hơi thuôn)
    cx, cy = 240, 225
    norm_r = ((xx - cx) / 88.0) ** 2 + ((yy - cy) / 82.0) ** 2
    apple = norm_r <= 1.0
    # Đốm bóng đổ phía dưới
    shadow = (((xx - 255) / 96.0) ** 2 + ((yy - 300) / 22.0) ** 2 <= 1.0) & (~apple)
    img[shadow] = (img[shadow].astype(np.float32) * 0.52).astype(np.uint8)

    # Ánh sáng 3D trên vỏ táo (vùng chói trắng nhẹ ở góc trên trái -> S thấp hơn)
    spec = np.exp(-((xx - 205) ** 2 + (yy - 180) ** 2) / 550.0)
    shade = np.clip(0.95 - 0.35 * norm_r - 0.15 * ((xx - cx) / 88.0 + (yy - cy) / 82.0) * 0.5, 0.32, 0.98)
    ah = np.mod(3.0 + rng.normal(0, 2.5, (h, w)), 360.0)
    as_ = np.clip(0.88 - 0.42 * spec, 0.36, 0.96)
    av = np.clip(shade + 0.28 * spec, 0.30, 0.99)
    apple_rgb = _hsv_pixel_to_rgb(ah, as_, av)
    img[apple] = apple_rgb[apple]

    # Cuống táo nâu & lá xanh nhỏ phía trên
    stem = (np.abs(xx - 240) <= 4) & (yy >= 122) & (yy <= 150)
    leaf = (((xx - 263) / 24.0) ** 2 + ((yy - 134) / 11.0) ** 2 <= 1.0)
    img[stem] = [95, 62, 35]
    img[leaf] = [55, 148, 52]

    img_noisy = add_salt_pepper_noise(img, density=0.012, seed=202)
    gt_mask = np.where(apple, 255, 0).astype(np.uint8)
    return img_noisy, gt_mask


def make_scene_03_green_leaf(rng: np.random.Generator, h: int = 400, w: int = 560):
    """Ảnh 03: Lá/cụm vật thể màu Xanh lá trên nền đất sỏi & lá vàng úa."""
    yy, xx = np.mgrid[0:h, 0:w]
    # Nền đất sỏi nâu xám + vân đất
    tex = rng.normal(0, 9, (h, w))
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[:, :, 0] = np.clip(138 + tex, 95, 185).astype(np.uint8)
    img[:, :, 1] = np.clip(118 + tex, 80, 160).astype(np.uint8)
    img[:, :, 2] = np.clip(92 + tex, 60, 130).astype(np.uint8)

    # Lá khô vàng úa gây nhiễu (gần sắc vàng-lục)
    dry_leaf = ((xx - 105) / 65.0) ** 2 + ((yy - 120) / 36.0) ** 2 <= 1.0
    img[dry_leaf] = [188, 172, 62]
    teal_pebble = ((xx - 465) ** 2 + (yy - 310) ** 2) <= 40 ** 2
    img[teal_pebble] = [52, 165, 168]

    # Chiếc lá xanh tươi ở trung tâm (dạng elip nghiêng + gân lá)
    dx = (xx - 295) * np.cos(-0.35) - (yy - 205) * np.sin(-0.35)
    dy = (xx - 295) * np.sin(-0.35) + (yy - 205) * np.cos(-0.35)
    leaf = (dx / 135.0) ** 2 + (dy / 68.0) ** 2 <= 1.0

    lh = 118.0 + 22.0 * (dx / 135.0) + rng.normal(0, 2.5, (h, w))
    ls = np.clip(0.76 - 0.24 * (dy / 68.0) ** 2, 0.38, 0.92)
    lv = np.clip(0.78 - 0.34 * (dy / 68.0) + 0.12 * np.exp(-((dx + 25) ** 2 + dy ** 2) / 2500.0), 0.30, 0.95)
    leaf_rgb = _hsv_pixel_to_rgb(lh, ls, lv)
    img[leaf] = leaf_rgb[leaf]

    img_noisy = add_salt_pepper_noise(img, density=0.015, seed=303)
    gt_mask = np.where(leaf, 255, 0).astype(np.uint8)
    return img_noisy, gt_mask


def make_scene_04_blue_sign(rng: np.random.Generator, h: int = 400, w: int = 560):
    """Ảnh 04: Biển chỉ dẫn màu Xanh dương trên nền bầu trời xanh nhạt và nhà bê tông."""
    yy, xx = np.mgrid[0:h, 0:w]
    img = np.zeros((h, w, 3), dtype=np.uint8)
    # Nền trời xanh nhạt cyan (S ~0.28, V ~0.95)
    img[:, :, 0] = np.clip(175 + yy * 0.08 + rng.normal(0, 3, (h, w)), 155, 225).astype(np.uint8)
    img[:, :, 1] = np.clip(212 + yy * 0.05 + rng.normal(0, 3, (h, w)), 190, 242).astype(np.uint8)
    img[:, :, 2] = np.clip(245 + rng.normal(0, 3, (h, w)), 220, 255).astype(np.uint8)

    # Tòa nhà xám-xanh phía dưới
    bldg = yy >= 260
    img[bldg] = [148, 158, 170]
    # Ô cửa sổ màu xanh ngọc nhạt (gần blue)
    win = (xx >= 420) & (xx <= 505) & (yy >= 285) & (yy <= 365)
    img[win] = [75, 185, 205]

    # Biển chỉ dẫn hình chữ nhật bo góc màu xanh dương (tâm 265, 175)
    sign = (xx >= 145) & (xx <= 385) & (yy >= 95) & (yy <= 245)
    # Ký hiệu mũi tên trắng bên trong biển
    arrow_shaft = (xx >= 248) & (xx <= 282) & (yy >= 155) & (yy <= 218)
    arrow_head = (yy >= 122) & (yy <= 162) & (np.abs(xx - 265) <= (yy - 120) * 1.0)
    target = sign & (~arrow_shaft) & (~arrow_head)

    bh = 218.0 + 16.0 * ((xx - 265) / 120.0) + rng.normal(0, 2.0, (h, w))
    bs = np.clip(0.84 - 0.22 * ((yy - 95) / 150.0), 0.50, 0.94)
    bv = np.clip(0.86 - 0.30 * ((xx - 145) / 240.0), 0.36, 0.94)
    blue_rgb = _hsv_pixel_to_rgb(bh, bs, bv)

    img[sign] = [245, 248, 252]
    img[target] = blue_rgb[target]

    img_noisy = add_salt_pepper_noise(img, density=0.018, seed=404)
    gt_mask = np.where(target, 255, 0).astype(np.uint8)
    return img_noisy, gt_mask


def make_scene_05_yellow_ball_noisy(rng: np.random.Generator, h: int = 400, w: int = 560):
    """Ảnh 05: Bóng màu Vàng trên sân cỏ/nền sẫm kèm vật màu cam & nhiễu muối tiêu dày 3.0%."""
    yy, xx = np.mgrid[0:h, 0:w]
    img = np.zeros((h, w, 3), dtype=np.uint8)
    grass_noise = rng.normal(0, 8, (h, w))
    img[:, :, 0] = np.clip(48 + grass_noise, 25, 85).astype(np.uint8)
    img[:, :, 1] = np.clip(102 + grass_noise, 70, 145).astype(np.uint8)
    img[:, :, 2] = np.clip(52 + grass_noise, 30, 90).astype(np.uint8)

    # Cọc tiêu màu cam-vàng gây nhiễu bên trái (gần dải ngưỡng rộng của vàng)
    cone = (yy >= 150) & (yy <= 320) & (np.abs(xx - 110) <= (yy - 140) * 0.28)
    img[cone] = [240, 155, 35]

    # Quả bóng màu vàng (tâm 325, 210, bán kính 82)
    cx, cy, rad = 325, 210, 82
    r2 = (xx - cx) ** 2 + (yy - cy) ** 2
    ball = r2 <= rad ** 2
    spec = np.exp(-((xx - 295) ** 2 + (yy - 175) ** 2) / 1100.0)
    yh = 54.0 + 7.0 * ((xx - cx) / rad) + rng.normal(0, 1.8, (h, w))
    ys = np.clip(0.88 - 0.40 * spec, 0.40, 0.96)
    yv = np.clip(0.92 - 0.42 * (r2 / (rad ** 2)) + 0.15 * spec, 0.36, 0.99)
    img[ball] = _hsv_pixel_to_rgb(yh, ys, yv)[ball]

    # Nhiễu muối tiêu mật độ cao 3.0% để kiểm chứng hiệu quả lọc trung vị
    img_noisy = add_salt_pepper_noise(img, density=0.030, seed=505)
    gt_mask = np.where(ball, 255, 0).astype(np.uint8)
    return img_noisy, gt_mask


def make_scene_06_multi_color(rng: np.random.Generator, h: int = 400, w: int = 560):
    """Ảnh 06: Cảnh đa đối tượng 4 màu (Đỏ, Xanh lá, Xanh dương, Vàng) trên nền xám nhạt."""
    yy, xx = np.mgrid[0:h, 0:w]
    bg_noise = rng.normal(0, 4, (h, w))
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[:, :, 0] = np.clip(212 + bg_noise, 190, 235).astype(np.uint8)
    img[:, :, 1] = np.clip(214 + bg_noise, 190, 235).astype(np.uint8)
    img[:, :, 2] = np.clip(218 + bg_noise, 195, 240).astype(np.uint8)

    masks = {}
    # 1. Hình tròn Đỏ (trên trái)
    m_red = ((xx - 145) ** 2 + (yy - 115) ** 2) <= 58 ** 2
    img[m_red] = _hsv_pixel_to_rgb(
        np.full((h, w), 358.0),
        np.full((h, w), 0.85),
        np.clip(0.88 - 0.2 * ((xx - 130) / 60.0 + (yy - 100) / 60.0) * 0.4, 0.45, 0.95),
    )[m_red]
    masks["red"] = m_red

    # 2. Hình vuông Xanh lá (trên phải)
    m_green = (xx >= 355) & (xx <= 475) & (yy >= 55) & (yy <= 175)
    img[m_green] = _hsv_pixel_to_rgb(
        np.full((h, w), 122.0),
        np.full((h, w), 0.80),
        np.clip(0.82 - 0.15 * ((xx - 355) / 120.0), 0.48, 0.92),
    )[m_green]
    masks["green"] = m_green

    # 3. Hình chữ nhật Xanh dương (dưới trái)
    m_blue = (xx >= 80) & (xx <= 215) & (yy >= 245) & (yy <= 345)
    img[m_blue] = _hsv_pixel_to_rgb(
        np.full((h, w), 215.0),
        np.full((h, w), 0.82),
        np.clip(0.85 - 0.18 * ((yy - 245) / 100.0), 0.48, 0.94),
    )[m_blue]
    masks["blue"] = m_blue

    # 4. Hình tròn Vàng (dưới phải)
    m_yellow = ((xx - 415) ** 2 + (yy - 295) ** 2) <= 56 ** 2
    img[m_yellow] = _hsv_pixel_to_rgb(
        np.full((h, w), 55.0),
        np.full((h, w), 0.88),
        np.clip(0.94 - 0.15 * ((xx - 400) / 60.0), 0.55, 0.98),
    )[m_yellow]
    masks["yellow"] = m_yellow

    img_noisy = add_salt_pepper_noise(img, density=0.010, seed=606)
    return img_noisy, masks


def main():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    img_dir = os.path.join(base_dir, "dataset", "images")
    mask_dir = os.path.join(base_dir, "dataset", "masks")
    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(mask_dir, exist_ok=True)

    rng = np.random.default_rng(2026)

    scenes = [
        ("01_bien_bao_do", make_scene_01_red_sign(rng)),
        ("02_qua_tao_do", make_scene_02_red_apple(rng)),
        ("03_la_cay_xanh", make_scene_03_green_leaf(rng)),
        ("04_bien_chi_dan_xanh_duong", make_scene_04_blue_sign(rng)),
        ("05_bong_vang_nhieu", make_scene_05_yellow_ball_noisy(rng)),
    ]

    for name, (img, gt) in scenes:
        save_image_rgb(os.path.join(img_dir, f"{name}.png"), img)
        save_image_rgb(os.path.join(mask_dir, f"{name}_mask.png"), gt)
        print(f"Da tao: {name}.png | foreground px = {int(np.sum(gt > 0))}")

    img6, masks6 = make_scene_06_multi_color(rng)
    save_image_rgb(os.path.join(img_dir, "06_da_doi_tuong_mau.png"), img6)
    for color_key, m in masks6.items():
        gt = np.where(m, 255, 0).astype(np.uint8)
        save_image_rgb(os.path.join(mask_dir, f"06_da_doi_tuong_mau_{color_key}_mask.png"), gt)
    print("Da tao: 06_da_doi_tuong_mau.png + 4 ground-truth masks (red, green, blue, yellow)")


if __name__ == "__main__":
    main()
