# CV Studio — Chuyển Đổi Không Gian Màu & Phân Đoạn Ảnh

Ứng dụng desktop viết bằng **Python (PyQt5, OpenCV, NumPy)** hỗ trợ chuyển đổi trực quan giữa các mô hình màu (**RGB, CMY, CMYK, HSV**), phân đoạn màu theo thời gian thực và so sánh, đánh giá định lượng từng kênh màu đơn lẻ lẫn 4 hệ màu.

## Tính năng chính

- **Tab 1 — Không Gian Màu & Kênh Màu (`RGB / CMY / CMYK / HSV`)**:
  - Chuyển đổi ảnh đầu vào sang các mô hình màu RGB, CMY, CMYK, HSV.
  - Hiển thị từng kênh màu riêng biệt ở chế độ **tô màu đặc trưng (Color-Mapped)** hoặc **ảnh mức xám (Grayscale)**.
- **Tab 2 — Phân Đoạn Màu Realtime (`RGB vs HSV`)**:
  - Điều chỉnh ngưỡng lọc theo từng kênh bằng thanh trượt (`QSlider`) với tốc độ phản hồi thời gian thực (có cơ chế caching & tối ưu kích thước ảnh).
  - Tích hợp sẵn các bộ ngưỡng gợi ý nhanh (**Presets**) và ảnh mẫu 3D đổ bóng (**Shaded Spheres**) để thử nghiệm ngay.
- **Tab 3 — So Sánh Từng Kênh Màu & 4 Hệ Màu (`Comparison`)**:
  - Đánh giá định lượng toàn bộ 13 kênh màu dựa trên các chỉ số: cường độ trung bình ($\mu$), độ tương phản RMS ($\sigma$), Shannon Entropy, ngưỡng Otsu ($T^*$), hệ số tách biệt Fisher/Otsu ($\eta$), độ bất biến ánh sáng/bóng đổ, IoU và số vùng liên thông.
  - Đối sánh trực tiếp cặp kênh màu A – B kèm giải thích phân tích.
- **Giao diện hiện đại**: Hỗ trợ chuyển đổi qua lại giữa **Dark Mode** và **Light Mode**.

## Cấu trúc thư mục

```text
.
├── main.py              # Điểm khởi chạy ứng dụng & ApplicationController
├── core/
│   └── image_ops.py     # Xử lý ảnh, chuyển đổi mô hình màu, phân đoạn & đánh giá định lượng
├── ui/
│   └── main_window.py   # Giao diện PyQt5 (3 Tab, Dark/Light Theme QSS)
├── assets/
│   └── logo.png         # Logo / biểu tượng ứng dụng
├── requirements.txt     # Danh sách thư viện phụ thuộc
└── .gitignore           # Cấu hình loại trừ file tạm và thư mục Rác
```

## Yêu cầu & Cài đặt

- **Python** 3.8 trở lên

Cài đặt các thư viện cần thiết:

```bash
pip install -r requirements.txt
```

## Chạy ứng dụng

```bash
python main.py
```
