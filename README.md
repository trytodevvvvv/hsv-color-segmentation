# Hệ thống Tách và Nhận biết Màu Đối tượng trong Không gian HSV

Bài tập lớn môn **Xử lý ảnh và thị giác máy tính (IT3243)** – Mã đề tài **2** – **Nhóm 17** (Khoa Công nghệ thông tin, Trường Đại học Công nghệ Đông Á).

## Thành viên thực hiện
- **Đặng Bảo Hưng** (MSV: `20233224`, Lớp: `DCCNTT.14.9`) – Trưởng nhóm
- **Nguyễn Duy Lợi** (MSV: `20233307`, Lớp: `DCCNTT.14.9`) – Thành viên

## Các thuật toán cốt lõi tự cài đặt
1. `rgb_to_hsv_manual` (`modules/color_space.py`): Chuyển đổi không gian màu RGB sang HSV theo công thức chuẩn hóa kênh H, S, V và quy đổi thang 8-bit (`H: 0..179, S: 0..255, V: 0..255`).
2. `create_hsv_mask_manual` (`modules/color_space.py`): Tạo mặt nạ nhị phân theo ngưỡng H, S, V (hỗ trợ dải kép hai đầu cho màu Đỏ).
3. `median_filter_manual` (`modules/filters.py`): Bộ lọc trung vị 2D cửa sổ trượt `k x k` khử nhiễu muối tiêu trên mặt nạ nhị phân.
4. `erode_manual`, `dilate_manual`, `opening_manual`, `closing_manual` (`modules/morphology.py`): Các phép toán hình thái học nhị phân Co, Giãn, Mở, Đóng với phần tử cấu trúc hình tròn/vuông/chữ thập.
5. `circular_mean_hue` & `evaluate_segmentation` (`modules/object_detector.py`, `modules/metrics.py`): Nhận biết màu chủ đạo bằng trung bình vòng tròn góc Hue và tính các chỉ số `Pixel Accuracy`, `IoU`, `Precision`, `Recall`, `Dice (F1)` so với nhãn tham chiếu.
6. Giao diện tương tác Tkinter (`ui/app.py`): Tích hợp sẵn bộ **6 ảnh mẫu thực nghiệm**, hỗ trợ **mở ảnh riêng từ máy tính**, **bấm chuột trực tiếp lên ảnh gốc để lấy mẫu ngưỡng HSV (Eyedropper)**, chế độ **tách đa màu (4 màu cơ bản)** và cửa sổ so sánh 3 mức ngưỡng.

## Hướng dẫn chạy
Nhấp đúp tệp `run.bat` trên Windows để mở nhanh ứng dụng, hoặc chạy từ dòng lệnh:
```bash
pip install -r requirements.txt
python scripts/verify_algorithms.py
python scripts/generate_dataset.py
python scripts/run_experiments.py
python main.py
```
