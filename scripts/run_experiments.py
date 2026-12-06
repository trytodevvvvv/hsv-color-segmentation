# -*- coding: utf-8 -*-
"""Script chạy toàn bộ thực nghiệm, xuất ảnh trực quan, biểu đồ và bảng số liệu CSV."""

import csv
import os
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from modules.color_presets import get_threshold_variants
from modules.image_io import load_image_rgb, load_mask
from modules.pipeline import PipelineParams, compare_threshold_variants, run_hsv_pipeline


plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial"]
plt.rcParams["axes.unicode_minus"] = False


EXPERIMENT_CASES = [
    ("01_bien_bao_do", "red", "01_bien_bao_do.png", "01_bien_bao_do_mask.png", "Biển báo đỏ (nhiễu 1.5%)"),
    ("02_qua_tao_do", "red", "02_qua_tao_do.png", "02_qua_tao_do_mask.png", "Quả táo đỏ trên nền gỗ"),
    ("03_la_cay_xanh", "green", "03_la_cay_xanh.png", "03_la_cay_xanh_mask.png", "Lá cây xanh trên nền đất"),
    ("04_bien_chi_dan_xanh_duong", "blue", "04_bien_chi_dan_xanh_duong.png", "04_bien_chi_dan_xanh_duong_mask.png", "Biển chỉ dẫn xanh dương"),
    ("05_bong_vang_nhieu", "yellow", "05_bong_vang_nhieu.png", "05_bong_vang_nhieu_mask.png", "Bóng vàng (nhiễu dày 3.0%)"),
    ("06_da_doi_tuong_red", "red", "06_da_doi_tuong_mau.png", "06_da_doi_tuong_mau_red_mask.png", "Đa đối tượng - Tách Đỏ"),
    ("06_da_doi_tuong_green", "green", "06_da_doi_tuong_mau.png", "06_da_doi_tuong_mau_green_mask.png", "Đa đối tượng - Tách Xanh lá"),
    ("06_da_doi_tuong_blue", "blue", "06_da_doi_tuong_mau.png", "06_da_doi_tuong_mau_blue_mask.png", "Đa đối tượng - Tách Xanh dương"),
    ("06_da_doi_tuong_yellow", "yellow", "06_da_doi_tuong_mau.png", "06_da_doi_tuong_mau_yellow_mask.png", "Đa đối tượng - Tách Vàng"),
]


def save_stage_grid(case_id: str, title: str, res, gt_mask: np.ndarray, out_path: str) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 8.2), dpi=160)
    panels = [
        (res.input_rgb, "1. Ảnh đầu vào (RGB)", None),
        (res.raw_mask, f"2. Mặt nạ thô HSV\n(Acc={res.metrics_raw.pixel_accuracy:.2f}%, IoU={res.metrics_raw.iou:.2f}%)", "gray"),
        (res.median_mask, f"3. Sau Lọc trung vị 5x5\n(Acc={res.metrics_median.pixel_accuracy:.2f}%, IoU={res.metrics_median.iou:.2f}%)", "gray"),
        (res.final_mask, f"4. Sau Hình thái học (Mở+Đóng)\n(Acc={res.metrics_final.pixel_accuracy:.2f}%, IoU={res.metrics_final.iou:.2f}%)", "gray"),
        (res.segmented_rgb, "5. Đối tượng tách nền", None),
        (res.annotated_rgb, "6. Kết quả nhận biết màu & Khung bao", None),
    ]
    for ax, (img, sub, cmap) in zip(axes.flat, panels):
        ax.imshow(img, cmap=cmap)
        ax.set_title(sub, fontsize=10.5, fontweight="bold")
        ax.axis("off")

    fig.suptitle(f"Quy trình tách và nhận biết màu HSV - {title}", fontsize=13, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def save_threshold_grid(case_id: str, title: str, comp, gt_mask: np.ndarray, out_path: str) -> None:
    fig, axes = plt.subplots(2, 4, figsize=(15.5, 7.6), dpi=160)
    # Cột 0: Ảnh gốc và Ground Truth
    axes[0, 0].imshow(comp["standard"][1].input_rgb)
    axes[0, 0].set_title("Ảnh gốc", fontsize=10.5, fontweight="bold")
    axes[0, 0].axis("off")

    axes[1, 0].imshow(gt_mask, cmap="gray")
    axes[1, 0].set_title("Nhãn tham chiếu (GT)", fontsize=10.5, fontweight="bold")
    axes[1, 0].axis("off")

    order = [("strict", "Ngưỡng Hẹp"), ("standard", "Ngưỡng Chuẩn"), ("wide", "Ngưỡng Rộng")]
    for col_idx, (k, lbl) in enumerate(order, start=1):
        cfg, res = comp[k]
        m = res.metrics_final
        axes[0, col_idx].imshow(res.final_mask, cmap="gray")
        axes[0, col_idx].set_title(f"{lbl} - Mặt nạ sạch\nAcc={m.pixel_accuracy:.2f}% | IoU={m.iou:.2f}%", fontsize=10, fontweight="bold")
        axes[0, col_idx].axis("off")

        axes[1, col_idx].imshow(res.annotated_rgb)
        axes[1, col_idx].set_title(f"{lbl} - Nhận biết\nPrec={m.precision:.2f}% | Rec={m.recall:.2f}%", fontsize=10)
        axes[1, col_idx].axis("off")

    fig.suptitle(f"So sánh khi thay đổi ngưỡng màu HSV - {title}", fontsize=13, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    img_dir = os.path.join(base_dir, "dataset", "images")
    mask_dir = os.path.join(base_dir, "dataset", "masks")
    res_dir = os.path.join(base_dir, "results")
    os.makedirs(res_dir, exist_ok=True)

    ablation_rows = []
    threshold_rows = []

    for case_id, color_key, img_file, mask_file, desc in EXPERIMENT_CASES:
        rgb = load_image_rgb(os.path.join(img_dir, img_file))
        gt = load_mask(os.path.join(mask_dir, mask_file))

        # 1. Đánh giá từng bước (Ablation) với ngưỡng chuẩn
        std_cfg = get_threshold_variants(color_key)["standard"]
        std_params = PipelineParams(
            lower=std_cfg.lower,
            upper=std_cfg.upper,
            lower2=std_cfg.lower2,
            upper2=std_cfg.upper2,
            median_ksize=5,
            morph_op="open_close",
            morph_ksize=5,
            morph_shape="ellipse",
            min_area=150,
        )
        res_std = run_hsv_pipeline(rgb, std_params, gt_mask=gt)
        save_stage_grid(case_id, desc, res_std, gt, os.path.join(res_dir, f"stage_{case_id}.png"))

        mr, mm, mf = res_std.metrics_raw, res_std.metrics_median, res_std.metrics_final
        detected_lbl = res_std.objects[0].color_label if res_std.objects else "Không thấy"
        ablation_rows.append({
            "case_id": case_id,
            "desc": desc,
            "color_key": color_key,
            "detected_label": detected_lbl,
            "num_objects": len(res_std.objects),
            "elapsed_ms": res_std.elapsed_ms,
            "raw_acc": mr.pixel_accuracy, "raw_iou": mr.iou, "raw_fp": mr.fp, "raw_fn": mr.fn,
            "med_acc": mm.pixel_accuracy, "med_iou": mm.iou, "med_fp": mm.fp, "med_fn": mm.fn,
            "final_acc": mf.pixel_accuracy, "final_iou": mf.iou,
            "final_prec": mf.precision, "final_rec": mf.recall, "final_f1": mf.dice_f1,
            "final_tp": mf.tp, "final_fp": mf.fp, "final_fn": mf.fn,
        })

        # 2. So sánh 3 mức ngưỡng (Strict / Standard / Wide)
        comp = compare_threshold_variants(rgb, color_key=color_key, gt_mask=gt)
        if not case_id.startswith("06_") or case_id == "06_da_doi_tuong_red":
            save_threshold_grid(case_id, desc, comp, gt, os.path.join(res_dir, f"thresh_{case_id}.png"))

        for v_key in ["strict", "standard", "wide"]:
            cfg, r_v = comp[v_key]
            mv = r_v.metrics_final
            threshold_rows.append({
                "case_id": case_id,
                "desc": desc,
                "variant": v_key,
                "variant_name": cfg.variant_name,
                "acc": mv.pixel_accuracy,
                "iou": mv.iou,
                "precision": mv.precision,
                "recall": mv.recall,
                "dice_f1": mv.dice_f1,
                "tp": mv.tp,
                "fp": mv.fp,
                "fn": mv.fn,
            })

    # Lưu CSV
    with open(os.path.join(res_dir, "ablation_metrics.csv"), "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(ablation_rows[0].keys()))
        writer.writeheader()
        writer.writerows(ablation_rows)

    with open(os.path.join(res_dir, "threshold_comparison.csv"), "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(threshold_rows[0].keys()))
        writer.writeheader()
        writer.writerows(threshold_rows)

    # Biểu đồ 1: So sánh IoU qua các bước xử lý (Thô -> Trung vị -> Hình thái)
    main_cases = ablation_rows[:5]
    short_names = [
        "01. Biển báo đỏ",
        "02. Quả táo đỏ",
        "03. Lá cây xanh",
        "04. Biển xanh dương",
        "05. Bóng vàng (3%)",
    ]
    x = np.arange(len(short_names))
    w = 0.25
    fig, ax = plt.subplots(figsize=(10.8, 5.0), dpi=180)
    ax.bar(x - w, [r["raw_iou"] for r in main_cases], w, label="Mặt nạ thô HSV", color="#d95f02")
    ax.bar(x, [r["med_iou"] for r in main_cases], w, label="Sau Lọc trung vị (5×5)", color="#7570b3")
    ax.bar(x + w, [r["final_iou"] for r in main_cases], w, label="Sau Hình thái học (Mở+Đóng)", color="#1b9e77")
    ax.set_ylabel("Chỉ số IoU (%)", fontsize=10.5)
    ax.set_title("Hiệu quả cải thiện chỉ số IoU qua từng bước xử lý hậu kỳ", fontsize=12, fontweight="bold", pad=10)
    ax.set_xticks(x)
    ax.set_xticklabels(short_names, fontsize=9.5)
    ax.set_ylim(0, 118)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 0.99), ncol=3, frameon=True, fontsize=9.5)
    for p in ax.patches:
        ax.annotate(f"{p.get_height():.2f}", (p.get_x() + p.get_width() / 2, p.get_height() + 1.2), ha="center", fontsize=8)
    plt.tight_layout()
    fig.savefig(os.path.join(res_dir, "chart_ablation_iou.png"))
    plt.close(fig)

    # Biểu đồ 2: So sánh IoU theo 3 mức ngưỡng (Hẹp / Chuẩn / Rộng)
    strict_iou = [r["iou"] for r in threshold_rows if r["variant"] == "strict"][:5]
    std_iou = [r["iou"] for r in threshold_rows if r["variant"] == "standard"][:5]
    wide_iou = [r["iou"] for r in threshold_rows if r["variant"] == "wide"][:5]
    fig, ax = plt.subplots(figsize=(10.8, 5.0), dpi=180)
    ax.bar(x - w, strict_iou, w, label="Ngưỡng hẹp (Strict)", color="#e7298a")
    ax.bar(x, std_iou, w, label="Ngưỡng chuẩn (Standard)", color="#1b9e77")
    ax.bar(x + w, wide_iou, w, label="Ngưỡng rộng (Wide)", color="#377eb8")
    ax.set_ylabel("Chỉ số IoU (%)", fontsize=10.5)
    ax.set_title("So sánh chỉ số IoU khi thay đổi ngưỡng màu HSV (Hẹp / Chuẩn / Rộng)", fontsize=12, fontweight="bold", pad=10)
    ax.set_xticks(x)
    ax.set_xticklabels(short_names, fontsize=9.5)
    ax.set_ylim(0, 118)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 0.99), ncol=3, frameon=True, fontsize=9.5)
    for p in ax.patches:
        ax.annotate(f"{p.get_height():.2f}", (p.get_x() + p.get_width() / 2, p.get_height() + 1.2), ha="center", fontsize=8)
    plt.tight_layout()
    fig.savefig(os.path.join(res_dir, "chart_threshold_iou.png"))
    plt.close(fig)

    print("Hoan thanh chay thuc nghiem! Tom tat ket qua:")
    for r in ablation_rows:
        print(
            f"  {r['case_id']:26s} | Raw IoU={r['raw_iou']:6.2f}% -> Med IoU={r['med_iou']:6.2f}% -> Final IoU={r['final_iou']:6.2f}% | Final Acc={r['final_acc']:6.2f}% | Nhan={r['detected_label']}"
        )
    print("\nSo sanh 3 muc nguong (5 anh chinh):")
    for r in threshold_rows[:15]:
        print(
            f"  {r['case_id']:26s} | {r['variant']:8s} | Acc={r['acc']:6.2f}% | IoU={r['iou']:6.2f}% | Prec={r['precision']:6.2f}% | Rec={r['recall']:6.2f}%"
        )


if __name__ == "__main__":
    main()
