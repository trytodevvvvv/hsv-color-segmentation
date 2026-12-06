# -*- coding: utf-8 -*-
"""Giao diện người dùng desktop (Tkinter) cho bài toán Tách và nhận biết màu đối tượng trong không gian HSV."""

import os
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from typing import Dict, Optional
import numpy as np
from PIL import Image, ImageTk

from modules.color_presets import STANDARD_PRESETS, classify_hsv_color_name, get_threshold_variants
from modules.color_space import rgb_to_hsv_manual
from modules.image_io import load_image_rgb, load_mask, save_image_rgb
from modules.pipeline import (
    PipelineParams,
    PipelineResult,
    compare_threshold_variants,
    run_hsv_pipeline,
    run_multi_color_pipeline,
)


COLOR_LABELS_VI = {
    "red": "Đỏ (Red)",
    "green": "Xanh lá (Green)",
    "blue": "Xanh dương (Blue)",
    "yellow": "Vàng (Yellow)",
    "orange": "Cam (Orange)",
    "all": "Đa màu (4 màu cơ bản)",
    "custom": "Tùy chỉnh (Chấm màu trên ảnh)",
}

BUILTIN_SAMPLES = [
    ("01_bien_bao_do.png", "Mẫu 01: Biển báo đỏ", "red"),
    ("02_qua_tao_do.png", "Mẫu 02: Quả táo đỏ trên nền gỗ", "red"),
    ("03_la_cay_xanh.png", "Mẫu 03: Lá cây xanh ngoài trời", "green"),
    ("04_bien_chi_dan_xanh_duong.png", "Mẫu 04: Biển chỉ dẫn xanh dương", "blue"),
    ("05_bong_vang_nhieu.png", "Mẫu 05: Bóng vàng nhiễu muối tiêu", "yellow"),
    ("06_da_doi_tuong_mau.png", "Mẫu 06: Cảnh đa đối tượng 4 màu", "all"),
]

MORPH_LABELS_VI = {
    "open_close": "Mở + Đóng (Opening -> Closing)",
    "open": "Phép Mở (Opening)",
    "close": "Phép Đóng (Closing)",
    "erode": "Phép Co (Erosion)",
    "dilate": "Phép Giãn (Dilation)",
    "none": "Không dùng hình thái",
}


class HSVSegmentationApp:
    """Ứng dụng giao diện Tkinter trực quan cho quy trình tách và nhận biết màu HSV."""

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("Tách và Nhận biết Màu Đối tượng trong Không gian HSV - Nhóm 17")
        self.root.geometry("1360x840")
        self.root.minsize(1180, 740)

        self.base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.current_rgb: Optional[np.ndarray] = None
        self.current_gt_mask: Optional[np.ndarray] = None
        self.current_img_path: str = ""
        self.last_result: Optional[PipelineResult] = None
        self._photo_refs: Dict[str, ImageTk.PhotoImage] = {}
        self._input_orig_size = (1, 1)
        self._input_display_size = (1, 1)
        self._updating_ui = False
        self._sample_catalog = self._discover_samples()

        self._init_variables()
        self._build_ui()
        self._load_default_sample()

    def _discover_samples(self):
        img_dir = os.path.join(self.base_dir, "dataset", "images")
        samples = []
        known_files = set()
        for fname, label, default_c in BUILTIN_SAMPLES:
            fpath = os.path.join(img_dir, fname)
            if os.path.isfile(fpath):
                samples.append((label, fpath, default_c))
                known_files.add(fname)
        if os.path.isdir(img_dir):
            for fname in sorted(os.listdir(img_dir)):
                if fname.lower().endswith((".png", ".jpg", ".jpeg", ".bmp")) and fname not in known_files:
                    samples.append((f"Mẫu thêm: {fname}", os.path.join(img_dir, fname), "red"))
        return samples

    def _init_variables(self) -> None:
        self.var_sample_choice = tk.StringVar(value="")
        self.var_color = tk.StringVar(value="red")
        self.var_color_display = tk.StringVar(value=COLOR_LABELS_VI["red"])
        self.var_variant = tk.StringVar(value="standard")
        self.var_h_min = tk.IntVar(value=0)
        self.var_h_max = tk.IntVar(value=12)
        self.var_s_min = tk.IntVar(value=80)
        self.var_s_max = tk.IntVar(value=255)
        self.var_v_min = tk.IntVar(value=50)
        self.var_v_max = tk.IntVar(value=255)
        self.var_use_h2 = tk.BooleanVar(value=True)
        self.var_h2_min = tk.IntVar(value=166)
        self.var_h2_max = tk.IntVar(value=179)

        self.var_median_k = tk.IntVar(value=5)
        self.var_morph_op = tk.StringVar(value="open_close")
        self.var_morph_k = tk.IntVar(value=5)
        self.var_morph_shape = tk.StringVar(value="ellipse")
        self.var_min_area = tk.IntVar(value=150)
        self.var_noise_type = tk.StringVar(value="none")
        self.var_noise_level = tk.DoubleVar(value=0.02)

        self.var_sample_info = tk.StringVar(
            value="Chấm màu: Bấm chuột lên Ảnh 1 để lấy mẫu HSV tự động."
        )
        self.var_status = tk.StringVar(value="Sẵn sàng xử lý ảnh.")

    def _build_ui(self) -> None:
        main_pane = ttk.PanedWindow(self.root, orient=tk.HORIZONTAL)
        main_pane.pack(fill=tk.BOTH, expand=True, padx=6, pady=6)

        # Khung điều khiển bên trái (có thanh cuộn)
        left_container = ttk.Frame(main_pane, width=360)
        main_pane.add(left_container, weight=0)

        canvas = tk.Canvas(left_container, width=345, highlightthickness=0)
        scrollbar = ttk.Scrollbar(left_container, orient=tk.VERTICAL, command=canvas.yview)
        self.ctrl_frame = ttk.Frame(canvas, padding=6)
        self.ctrl_frame.bind(
            "<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
        )
        canvas.create_window((0, 0), window=self.ctrl_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)
        canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

        self._build_controls(self.ctrl_frame)

        # Khung hiển thị kết quả bên phải
        right_frame = ttk.Frame(main_pane, padding=4)
        main_pane.add(right_frame, weight=1)
        self._build_display_area(right_frame)

        # Thanh trạng thái dưới cùng
        status_bar = ttk.Label(
            self.root, textvariable=self.var_status, relief=tk.SUNKEN, anchor=tk.W, padding=(8, 3)
        )
        status_bar.pack(side=tk.BOTTOM, fill=tk.X)

    def _build_controls(self, parent: ttk.Frame) -> None:
        # 1. Nạp ảnh mẫu sẵn hoặc ảnh cá nhân & Nhãn tham chiếu
        sec_io = ttk.LabelFrame(parent, text="1. Dữ liệu đầu vào (Ảnh mẫu / Ảnh riêng)", padding=6)
        sec_io.pack(fill=tk.X, pady=(0, 6))

        sample_row = ttk.Frame(sec_io)
        sample_row.pack(fill=tk.X, pady=(0, 4))
        ttk.Label(sample_row, text="Ảnh mẫu sẵn:", width=12).pack(side=tk.LEFT)
        sample_labels = [s[0] for s in self._sample_catalog]
        cb_sample = ttk.Combobox(
            sample_row, textvariable=self.var_sample_choice, values=sample_labels, state="readonly"
        )
        cb_sample.pack(side=tk.LEFT, fill=tk.X, expand=True)
        cb_sample.bind("<<ComboboxSelected>>", lambda e: self._on_select_builtin_sample())

        btn_row = ttk.Frame(sec_io)
        btn_row.pack(fill=tk.X, pady=2)
        ttk.Button(btn_row, text="Mở ảnh riêng...", command=self._on_open_image).pack(
            side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 3)
        )
        ttk.Button(btn_row, text="Mở nhãn GT...", command=self._on_open_mask).pack(
            side=tk.LEFT, fill=tk.X, expand=True, padx=(3, 0)
        )

        self.lbl_file = ttk.Label(sec_io, text="Chưa chọn ảnh", wraplength=310, foreground="#1f4e79")
        self.lbl_file.pack(fill=tk.X, pady=(4, 0))
        self.lbl_gt = ttk.Label(sec_io, text="Nhãn tham chiếu (GT): Chưa có", wraplength=310)
        self.lbl_gt.pack(fill=tk.X)

        # 2. Chọn màu mục tiêu & bộ ngưỡng
        sec_color = ttk.LabelFrame(parent, text="2. Ngưỡng màu không gian HSV", padding=6)
        sec_color.pack(fill=tk.X, pady=(0, 6))

        r1 = ttk.Frame(sec_color)
        r1.pack(fill=tk.X, pady=2)
        ttk.Label(r1, text="Chế độ màu:", width=13).pack(side=tk.LEFT)
        cb_color = ttk.Combobox(
            r1, textvariable=self.var_color_display, values=list(COLOR_LABELS_VI.values()), state="readonly"
        )
        cb_color.pack(side=tk.LEFT, fill=tk.X, expand=True)
        cb_color.bind("<<ComboboxSelected>>", lambda e: self._on_select_color_combo())

        self.lbl_eyedropper = ttk.Label(
            sec_color, textvariable=self.var_sample_info, wraplength=310, foreground="#1e7145"
        )
        self.lbl_eyedropper.pack(fill=tk.X, pady=(2, 3))

        r2 = ttk.Frame(sec_color)
        r2.pack(fill=tk.X, pady=2)
        ttk.Label(r2, text="Mức ngưỡng:", width=13).pack(side=tk.LEFT)
        for v_key, v_lbl in [("strict", "Hẹp"), ("standard", "Chuẩn"), ("wide", "Rộng")]:
            ttk.Radiobutton(
                r2, text=v_lbl, variable=self.var_variant, value=v_key, command=self._apply_preset
            ).pack(side=tk.LEFT, padx=3)

        sliders = [
            ("H min (0..179)", self.var_h_min, 0, 179),
            ("H max (0..179)", self.var_h_max, 0, 179),
            ("S min (0..255)", self.var_s_min, 0, 255),
            ("S max (0..255)", self.var_s_max, 0, 255),
            ("V min (0..255)", self.var_v_min, 0, 255),
            ("V max (0..255)", self.var_v_max, 0, 255),
        ]
        for label, var, lo, hi in sliders:
            self._add_slider(sec_color, label, var, lo, hi)

        ttk.Checkbutton(
            sec_color,
            text="Dùng dải H thứ 2 (dành cho màu Đỏ vòng quanh 180)",
            variable=self.var_use_h2,
            command=self._run_processing,
        ).pack(anchor=tk.W, pady=(4, 2))
        self._add_slider(sec_color, "H2 min (0..179)", self.var_h2_min, 0, 179)
        self._add_slider(sec_color, "H2 max (0..179)", self.var_h2_max, 0, 179)

        # 3. Khử nhiễu & Hình thái học
        sec_post = ttk.LabelFrame(parent, text="3. Lọc trung vị & Phép toán hình thái", padding=6)
        sec_post.pack(fill=tk.X, pady=(0, 6))

        rm = ttk.Frame(sec_post)
        rm.pack(fill=tk.X, pady=2)
        ttk.Label(rm, text="Lọc trung vị k:", width=15).pack(side=tk.LEFT)
        for k_val, k_txt in [(1, "Tắt"), (3, "3x3"), (5, "5x5"), (7, "7x7")]:
            ttk.Radiobutton(
                rm, text=k_txt, variable=self.var_median_k, value=k_val, command=self._run_processing
            ).pack(side=tk.LEFT, padx=2)

        rmo = ttk.Frame(sec_post)
        rmo.pack(fill=tk.X, pady=2)
        ttk.Label(rmo, text="Hình thái học:", width=15).pack(side=tk.LEFT)
        cb_morph = ttk.Combobox(
            rmo, textvariable=self.var_morph_op, values=list(MORPH_LABELS_VI.keys()), state="readonly"
        )
        cb_morph.pack(side=tk.LEFT, fill=tk.X, expand=True)
        cb_morph.bind("<<ComboboxSelected>>", lambda e: self._run_processing())

        rmk = ttk.Frame(sec_post)
        rmk.pack(fill=tk.X, pady=2)
        ttk.Label(rmk, text="Kernel hình thái:", width=15).pack(side=tk.LEFT)
        for mk in [3, 5, 7]:
            ttk.Radiobutton(
                rmk, text=f"{mk}x{mk}", variable=self.var_morph_k, value=mk, command=self._run_processing
            ).pack(side=tk.LEFT, padx=4)

        rms = ttk.Frame(sec_post)
        rms.pack(fill=tk.X, pady=2)
        ttk.Label(rms, text="Dạng phần tử:", width=15).pack(side=tk.LEFT)
        for sh, sh_lbl in [("ellipse", "Tròn"), ("rect", "Vuông"), ("cross", "Chữ thập")]:
            ttk.Radiobutton(
                rms, text=sh_lbl, variable=self.var_morph_shape, value=sh, command=self._run_processing
            ).pack(side=tk.LEFT, padx=2)

        self._add_slider(sec_post, "Diện tích tối thiểu", self.var_min_area, 0, 2000)

        # 4. Thử nghiệm thêm nhiễu
        sec_noise = ttk.LabelFrame(parent, text="4. Thử nghiệm thêm nhiễu (tùy chọn)", padding=6)
        sec_noise.pack(fill=tk.X, pady=(0, 6))
        rn = ttk.Frame(sec_noise)
        rn.pack(fill=tk.X)
        for nt, nl in [("none", "Không"), ("salt_pepper", "Muối tiêu"), ("gaussian", "Gaussian")]:
            ttk.Radiobutton(
                rn, text=nl, variable=self.var_noise_type, value=nt, command=self._run_processing
            ).pack(side=tk.LEFT, padx=3)

        # 5. Nút hành động
        sec_act = ttk.Frame(parent)
        sec_act.pack(fill=tk.X, pady=4)
        ttk.Button(sec_act, text="Chạy tách & nhận biết màu", command=self._run_processing).pack(
            fill=tk.X, pady=2
        )
        ttk.Button(
            sec_act, text="So sánh 3 ngưỡng (Hẹp / Chuẩn / Rộng)", command=self._on_compare_thresholds
        ).pack(fill=tk.X, pady=2)
        ttk.Button(sec_act, text="Lưu ảnh kết quả...", command=self._on_save_results).pack(
            fill=tk.X, pady=2
        )

    def _add_slider(self, parent: ttk.Frame, label: str, var: tk.IntVar, lo: int, hi: int) -> None:
        row = ttk.Frame(parent)
        row.pack(fill=tk.X, pady=1)
        ttk.Label(row, text=label, width=15).pack(side=tk.LEFT)
        val_lbl = ttk.Label(row, text=str(var.get()), width=4, anchor=tk.E)
        val_lbl.pack(side=tk.RIGHT)

        def _on_slide(val_str: str) -> None:
            v = int(float(val_str))
            if self._updating_ui:
                return
            var.set(v)
            val_lbl.configure(text=str(v))
            if self.var_color.get() == "all":
                self._set_color_mode("custom")
            self._run_processing()

        scale = ttk.Scale(row, from_=lo, to=hi, orient=tk.HORIZONTAL, command=_on_slide)
        scale.set(var.get())
        scale.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=4)
        # Lưu tham chiếu cập nhật lại thanh trượt khi chọn preset hoặc chấm màu
        var.trace_add("write", lambda *_: (scale.set(var.get()), val_lbl.configure(text=str(var.get()))))

    def _build_display_area(self, parent: ttk.Frame) -> None:
        # Lưới 2x3 hiển thị 6 giai đoạn ảnh
        grid_frame = ttk.Frame(parent)
        grid_frame.pack(fill=tk.BOTH, expand=True)
        for r in range(2):
            grid_frame.rowconfigure(r, weight=1)
        for c in range(3):
            grid_frame.columnconfigure(c, weight=1)

        titles = [
            ("input", "1. Ảnh đầu vào (Bấm chuột để lấy mẫu HSV)"),
            ("raw", "2. Mặt nạ thô theo ngưỡng HSV"),
            ("median", "3. Sau Lọc trung vị (khử nhiễu)"),
            ("final", "4. Sau Hình thái học (làm sạch)"),
            ("seg", "5. Đối tượng tách nền"),
            ("annot", "6. Nhận biết màu & Khung bao"),
        ]
        self.panel_labels: Dict[str, ttk.Label] = {}
        for idx, (key, title) in enumerate(titles):
            r, c = divmod(idx, 3)
            box = ttk.LabelFrame(grid_frame, text=title, padding=3)
            box.grid(row=r, column=c, sticky="nsew", padx=3, pady=3)
            lbl = ttk.Label(
                box,
                anchor=tk.CENTER,
                background="#1e1e1e",
                cursor="crosshair" if key == "input" else "",
            )
            lbl.pack(fill=tk.BOTH, expand=True)
            if key == "input":
                lbl.bind("<Button-1>", self._on_click_input_image)
            self.panel_labels[key] = lbl

        # Bảng thông tin kết quả & đánh giá phía dưới
        bottom_frame = ttk.LabelFrame(parent, text="Thông tin đối tượng & Đánh giá độ chính xác (Pixel-level)", padding=5)
        bottom_frame.pack(fill=tk.X, pady=(6, 0))
        self.txt_metrics = tk.Text(bottom_frame, height=7, font=("Consolas", 10), wrap=tk.WORD)
        self.txt_metrics.pack(fill=tk.X, expand=True)

    def _set_color_mode(self, color_key: str) -> None:
        self.var_color.set(color_key)
        self.var_color_display.set(COLOR_LABELS_VI.get(color_key, COLOR_LABELS_VI["custom"]))

    def _on_select_color_combo(self) -> None:
        selected_disp = self.var_color_display.get()
        for k, v in COLOR_LABELS_VI.items():
            if v == selected_disp:
                self.var_color.set(k)
                break
        self._apply_preset()

    def _load_image_and_auto_mask(self, img_path: str, color_key: Optional[str] = None) -> None:
        self.current_img_path = img_path
        self.current_rgb = load_image_rgb(img_path)
        self.lbl_file.configure(
            text=f"Ảnh: {os.path.basename(img_path)} ({self.current_rgb.shape[1]}x{self.current_rgb.shape[0]})"
        )
        stem = os.path.splitext(os.path.basename(img_path))[0]
        masks_dir = os.path.join(self.base_dir, "dataset", "masks")
        auto_mask = os.path.join(masks_dir, f"{stem}_mask.png")

        if os.path.isfile(auto_mask):
            self.current_gt_mask = load_mask(auto_mask)
            self.lbl_gt.configure(text=f"Nhãn GT: {os.path.basename(auto_mask)}", foreground="#1e7145")
        else:
            # Kiểm tra bộ mặt nạ đa màu (ví dụ Ảnh 06)
            multi_parts = []
            for suffix in ("red", "green", "blue", "yellow"):
                p_sub = os.path.join(masks_dir, f"{stem}_{suffix}_mask.png")
                if os.path.isfile(p_sub):
                    multi_parts.append(load_mask(p_sub))
            if multi_parts:
                union_gt = multi_parts[0].copy()
                for m_part in multi_parts[1:]:
                    union_gt = np.maximum(union_gt, m_part)
                self.current_gt_mask = union_gt
                self.lbl_gt.configure(text=f"Nhãn GT: Hợp nhất {len(multi_parts)} màu", foreground="#1e7145")
            else:
                self.current_gt_mask = None
                self.lbl_gt.configure(text="Nhãn GT: Không bắt buộc (ảnh ngoài)", foreground="#555555")

        if color_key:
            self._set_color_mode(color_key)
            self._apply_preset()
        else:
            self._run_processing()

    def _load_default_sample(self) -> None:
        if self._sample_catalog:
            label, fpath, default_c = self._sample_catalog[0]
            self.var_sample_choice.set(label)
            self._load_image_and_auto_mask(fpath, color_key=default_c)

    def _on_select_builtin_sample(self) -> None:
        chosen = self.var_sample_choice.get()
        for label, fpath, default_c in self._sample_catalog:
            if label == chosen:
                try:
                    self._load_image_and_auto_mask(fpath, color_key=default_c)
                except Exception as exc:
                    messagebox.showerror("Lỗi tải ảnh mẫu", str(exc))
                break

    def _apply_preset(self) -> None:
        color_key = self.var_color.get()
        if color_key in ("all", "custom"):
            self._run_processing()
            return
        variant_key = self.var_variant.get()
        cfg = get_threshold_variants(color_key)[variant_key]
        self._updating_ui = True
        try:
            self.var_h_min.set(cfg.lower[0])
            self.var_s_min.set(cfg.lower[1])
            self.var_v_min.set(cfg.lower[2])
            self.var_h_max.set(cfg.upper[0])
            self.var_s_max.set(cfg.upper[1])
            self.var_v_max.set(cfg.upper[2])
            if cfg.lower2 is not None and cfg.upper2 is not None:
                self.var_use_h2.set(True)
                self.var_h2_min.set(cfg.lower2[0])
                self.var_h2_max.set(cfg.upper2[0])
            else:
                self.var_use_h2.set(False)
        finally:
            self._updating_ui = False
        self._run_processing()

    def _on_open_image(self) -> None:
        path = filedialog.askopenfilename(
            title="Chọn ảnh từ máy tính",
            initialdir=self.base_dir,
            filetypes=[("Ảnh", "*.png;*.jpg;*.jpeg;*.bmp"), ("Tất cả", "*.*")],
        )
        if not path:
            return
        try:
            self.var_sample_choice.set("(Ảnh riêng từ máy tính)")
            self._load_image_and_auto_mask(path, color_key=None)
        except Exception as exc:
            messagebox.showerror("Lỗi mở ảnh", str(exc))

    def _on_click_input_image(self, event: tk.Event) -> None:
        if self.current_rgb is None:
            return
        lbl = self.panel_labels["input"]
        tw, th = self._input_display_size
        ow, oh = self._input_orig_size
        if tw <= 0 or th <= 0:
            return
        ox = max(0, (lbl.winfo_width() - tw) // 2)
        oy = max(0, (lbl.winfo_height() - th) // 2)
        rx, ry = event.x - ox, event.y - oy
        if rx < 0 or ry < 0 or rx >= tw or ry >= th:
            return

        px = min(ow - 1, max(0, int(rx * ow / tw)))
        py = min(oh - 1, max(0, int(ry * oh / th)))

        # Lấy trung vị vùng 3x3 quanh điểm bấm để tránh nhiễu 1 pixel
        x0, x1 = max(0, px - 1), min(ow, px + 2)
        y0, y1 = max(0, py - 1), min(oh, py + 2)
        patch = self.current_rgb[y0:y1, x0:x1]
        med_rgb = np.median(patch.reshape(-1, 3), axis=0).astype(np.uint8).reshape(1, 1, 3)
        med_hsv = rgb_to_hsv_manual(med_rgb)[0, 0]
        h0, s0, v0 = int(med_hsv[0]), int(med_hsv[1]), int(med_hsv[2])
        r0, g0, b0 = int(med_rgb[0, 0, 0]), int(med_rgb[0, 0, 1]), int(med_rgb[0, 0, 2])
        color_name = classify_hsv_color_name(h0, s0, v0)

        h_tol = 12
        s_min = max(40, s0 - 65)
        v_min = max(35, v0 - 75)

        self._updating_ui = True
        try:
            self._set_color_mode("custom")
            self.var_s_min.set(s_min)
            self.var_s_max.set(255)
            self.var_v_min.set(v_min)
            self.var_v_max.set(255)
            if h0 - h_tol < 0:
                self.var_h_min.set(0)
                self.var_h_max.set(h0 + h_tol)
                self.var_use_h2.set(True)
                self.var_h2_min.set(180 + (h0 - h_tol))
                self.var_h2_max.set(179)
            elif h0 + h_tol > 179:
                self.var_h_min.set(0)
                self.var_h_max.set((h0 + h_tol) - 180)
                self.var_use_h2.set(True)
                self.var_h2_min.set(h0 - h_tol)
                self.var_h2_max.set(179)
            else:
                self.var_h_min.set(h0 - h_tol)
                self.var_h_max.set(h0 + h_tol)
                self.var_use_h2.set(False)
        finally:
            self._updating_ui = False

        self.var_sample_info.set(
            f"Điểm ({px},{py}): RGB=({r0},{g0},{b0}), HSV=({h0},{s0},{v0}) → {color_name}"
        )
        self._run_processing()

    def _on_open_mask(self) -> None:
        init_dir = os.path.join(self.base_dir, "dataset", "masks")
        path = filedialog.askopenfilename(
            title="Chọn ảnh nhãn tham chiếu (Ground Truth Mask)",
            initialdir=init_dir if os.path.isdir(init_dir) else self.base_dir,
            filetypes=[("Ảnh", "*.png;*.jpg;*.jpeg;*.bmp"), ("Tất cả", "*.*")],
        )
        if not path:
            return
        try:
            self.current_gt_mask = load_mask(path)
            self.lbl_gt.configure(text=f"Nhãn GT: {os.path.basename(path)}", foreground="#1e7145")
            self._run_processing()
        except Exception as exc:
            messagebox.showerror("Lỗi mở nhãn GT", str(exc))

    def _collect_params(self) -> PipelineParams:
        lower = (self.var_h_min.get(), self.var_s_min.get(), self.var_v_min.get())
        upper = (self.var_h_max.get(), self.var_s_max.get(), self.var_v_max.get())
        lower2 = (self.var_h2_min.get(), self.var_s_min.get(), self.var_v_min.get()) if self.var_use_h2.get() else None
        upper2 = (self.var_h2_max.get(), self.var_s_max.get(), self.var_v_max.get()) if self.var_use_h2.get() else None
        noise_t = self.var_noise_type.get()
        noise_lvl = 0.02 if noise_t == "salt_pepper" else (15.0 if noise_t == "gaussian" else 0.0)
        return PipelineParams(
            lower=lower,
            upper=upper,
            lower2=lower2,
            upper2=upper2,
            median_ksize=self.var_median_k.get(),
            morph_op=self.var_morph_op.get(),
            morph_ksize=self.var_morph_k.get(),
            morph_shape=self.var_morph_shape.get(),
            min_area=self.var_min_area.get(),
            noise_type=noise_t,
            noise_level=noise_lvl,
        )

    def _run_processing(self) -> None:
        if self.current_rgb is None:
            return
        gt = self.current_gt_mask
        if gt is not None and gt.shape[:2] != self.current_rgb.shape[:2]:
            gt = None

        if self.var_color.get() == "all":
            noise_t = self.var_noise_type.get()
            noise_lvl = 0.02 if noise_t == "salt_pepper" else (15.0 if noise_t == "gaussian" else 0.0)
            res = run_multi_color_pipeline(
                self.current_rgb,
                variant=self.var_variant.get(),
                gt_mask=gt,
                median_ksize=self.var_median_k.get(),
                morph_op=self.var_morph_op.get(),
                morph_ksize=self.var_morph_k.get(),
                morph_shape=self.var_morph_shape.get(),
                min_area=self.var_min_area.get(),
                noise_type=noise_t,
                noise_level=noise_lvl,
            )
        else:
            params = self._collect_params()
            res = run_hsv_pipeline(self.current_rgb, params, gt_mask=gt)
        self.last_result = res

        self._render_image("input", res.input_rgb)
        self._render_image("raw", res.raw_mask)
        self._render_image("median", res.median_mask)
        self._render_image("final", res.final_mask)
        self._render_image("seg", res.segmented_rgb)
        self._render_image("annot", res.annotated_rgb)

        self._update_metrics_text(res)
        self.var_status.set(
            f"Đã xử lý xong trong {res.elapsed_ms:.2f} ms | Phát hiện {len(res.objects)} đối tượng."
        )

    def _render_image(self, key: str, arr: np.ndarray) -> None:
        pil = Image.fromarray(arr)
        orig_size = pil.size
        pil.thumbnail((320, 240), Image.Resampling.LANCZOS)
        if key == "input":
            self._input_orig_size = orig_size
            self._input_display_size = pil.size
        tk_img = ImageTk.PhotoImage(pil)
        self._photo_refs[key] = tk_img
        self.panel_labels[key].configure(image=tk_img)

    def _update_metrics_text(self, res: PipelineResult) -> None:
        lines = []
        if res.objects:
            for obj in res.objects:
                lines.append(
                    f"• Đối tượng #{obj.object_id}: Màu={obj.color_label} | Diện tích={obj.area} px ({obj.area_ratio}%) | "
                    f"HSV_TB=({obj.mean_h}, {obj.mean_s}, {obj.mean_v}) | Tâm={obj.centroid} | BBox={obj.bbox}"
                )
        else:
            lines.append("• Không phát hiện đối tượng nào vượt ngưỡng diện tích tối thiểu.")

        if res.metrics_final is not None:
            mr, mm, mf = res.metrics_raw, res.metrics_median, res.metrics_final
            lines.append("-" * 96)
            lines.append(
                f"ĐÁNH GIÁ SO VỚI NHÃN THAM CHIẾU (Ground Truth - Tổng {mf.total_pixels} px):"
            )
            lines.append(
                f"  [1] Mặt nạ thô HSV      : Pixel Acc = {mr.pixel_accuracy:6.2f}% | IoU = {mr.iou:6.2f}% | Prec = {mr.precision:6.2f}% | Rec = {mr.recall:6.2f}% | F1 = {mr.dice_f1:6.2f}%"
            )
            lines.append(
                f"  [2] Sau Lọc trung vị    : Pixel Acc = {mm.pixel_accuracy:6.2f}% | IoU = {mm.iou:6.2f}% | Prec = {mm.precision:6.2f}% | Rec = {mm.recall:6.2f}% | F1 = {mm.dice_f1:6.2f}%"
            )
            lines.append(
                f"  [3] Sau Hình thái (Cuối): Pixel Acc = {mf.pixel_accuracy:6.2f}% | IoU = {mf.iou:6.2f}% | Prec = {mf.precision:6.2f}% | Rec = {mf.recall:6.2f}% | F1 = {mf.dice_f1:6.2f}% "
                f"(TP={mf.tp}, FP={mf.fp}, FN={mf.fn})"
            )
        else:
            lines.append("• Chưa có ảnh nhãn tham chiếu (Ground Truth) để tính Pixel Accuracy / IoU.")

        self.txt_metrics.configure(state=tk.NORMAL)
        self.txt_metrics.delete("1.0", tk.END)
        self.txt_metrics.insert(tk.END, "\n".join(lines))
        self.txt_metrics.configure(state=tk.DISABLED)

    def _on_compare_thresholds(self) -> None:
        if self.current_rgb is None:
            return
        color_key = self.var_color.get()
        if color_key in ("all", "custom"):
            color_key = "red"
        comp = compare_threshold_variants(
            self.current_rgb,
            color_key=color_key,
            gt_mask=self.current_gt_mask,
            median_ksize=self.var_median_k.get(),
            morph_op=self.var_morph_op.get(),
            morph_ksize=self.var_morph_k.get(),
            min_area=self.var_min_area.get(),
        )

        win = tk.Toplevel(self.root)
        win.title(f"So sánh 3 bộ ngưỡng HSV - {COLOR_LABELS_VI.get(color_key, color_key)}")
        win.geometry("1040x480")

        frame = ttk.Frame(win, padding=8)
        frame.pack(fill=tk.BOTH, expand=True)

        self._cmp_refs = []
        for idx, (k, (cfg, res)) in enumerate(comp.items()):
            col = ttk.LabelFrame(frame, text=cfg.variant_name, padding=5)
            col.grid(row=0, column=idx, padx=5, pady=5, sticky="nsew")
            frame.columnconfigure(idx, weight=1)

            pil = Image.fromarray(res.annotated_rgb)
            pil.thumbnail((310, 220), Image.Resampling.LANCZOS)
            tk_i = ImageTk.PhotoImage(pil)
            self._cmp_refs.append(tk_i)
            ttk.Label(col, image=tk_i).pack(pady=4)

            info = f"Ngưỡng 1: H[{cfg.lower[0]}..{cfg.upper[0]}], S[{cfg.lower[1]}..{cfg.upper[1]}], V[{cfg.lower[2]}..{cfg.upper[2]}]"
            if cfg.lower2:
                info += f"\nNgưỡng 2: H[{cfg.lower2[0]}..{cfg.upper2[0]}]"
            if res.metrics_final:
                m = res.metrics_final
                info += (
                    f"\nPixel Acc: {m.pixel_accuracy:.2f}% | IoU: {m.iou:.2f}%"
                    f"\nPrecision: {m.precision:.2f}% | Recall: {m.recall:.2f}%"
                    f"\nTP={m.tp}, FP={m.fp}, FN={m.fn}"
                )
            else:
                px = int(np.sum(res.final_mask > 127))
                info += f"\nSố pixel tách được: {px} | Số đối tượng: {len(res.objects)}"
            ttk.Label(col, text=info, justify=tk.LEFT).pack(anchor=tk.W, pady=4)

    def _on_save_results(self) -> None:
        if self.last_result is None:
            return
        out_dir = filedialog.askdirectory(title="Chọn thư mục lưu ảnh kết quả")
        if not out_dir:
            return
        stem = os.path.splitext(os.path.basename(self.current_img_path or "ket_qua"))[0]
        save_image_rgb(os.path.join(out_dir, f"{stem}_raw_mask.png"), self.last_result.raw_mask)
        save_image_rgb(os.path.join(out_dir, f"{stem}_median_mask.png"), self.last_result.median_mask)
        save_image_rgb(os.path.join(out_dir, f"{stem}_clean_mask.png"), self.last_result.final_mask)
        save_image_rgb(os.path.join(out_dir, f"{stem}_segmented.png"), self.last_result.segmented_rgb)
        save_image_rgb(os.path.join(out_dir, f"{stem}_annotated.png"), self.last_result.annotated_rgb)
        messagebox.showinfo("Thành công", f"Đã lưu 5 ảnh kết quả tại:\n{out_dir}")
