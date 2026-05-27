# 🔢 Nhận Diện Chữ Số Viết Tay (0-9) bằng CNN

## 📋 Giới thiệu
Ứng dụng sử dụng mạng nơ-ron tích chập (CNN) để nhận diện chữ số viết tay từ 0 đến 9, huấn luyện trên tập dữ liệu MNIST.

## 🏗️ Cấu trúc dự án

```
digit-recognition/
├── train_model.py          # Huấn luyện mô hình CNN
├── evaluate_model.py       # Đánh giá mô hình (Confusion Matrix, Report)
├── predict_digit.py        # Dự đoán nhanh trên tập test
├── app.py                  # Flask web server (API + giao diện)
├── digit_model.keras       # Mô hình đã huấn luyện (định dạng mới)
├── digit_model.h5          # Mô hình đã huấn luyện (tương thích cũ)
├── requirements.txt        # Danh sách thư viện cần cài
├── README.md               # Tài liệu hướng dẫn
└── templates/
    └── index.html          # ✅ Giao diện web (phải nằm trong thư mục này)
```

## 🔧 Cài đặt

```bash
# 1. Clone project
git clone <repo_url>
cd digit-recognition

# 2. Tạo môi trường ảo (khuyến khích)
python -m venv venv
source venv/bin/activate        # macOS/Linux
# venv\Scripts\activate         # Windows

# 3. Cài thư viện
pip install -r requirements.txt
```

## 🚀 Hướng dẫn sử dụng

### Bước 1 — Huấn luyện mô hình
```bash
python train_model.py
```
- Tự động tải dataset MNIST (60,000 ảnh train + 10,000 ảnh test)
- Áp dụng Data Augmentation bằng `tf.keras.layers` (không dùng ImageDataGenerator deprecated)
- Lưu model → `digit_model.keras` (và `digit_model.h5` để tương thích)
- Xuất biểu đồ Accuracy/Loss → `training_history.png`

### Bước 2 — Đánh giá mô hình (tuỳ chọn)
```bash
python evaluate_model.py
```
- In Classification Report (Precision, Recall, F1-Score)
- Xuất Confusion Matrix → `confusion_matrix.png`
- Hiển thị các ảnh bị đoán sai → `wrong_predictions.png`

### Bước 3 — Chạy ứng dụng web
```bash
python app.py
```
Mở trình duyệt tại: **http://localhost:5002**

- ✍️ Vẽ số trực tiếp trên canvas
- 🔢 Nhận diện 1 hoặc nhiều chữ số cùng lúc
- 📁 Upload ảnh chữ số (hỗ trợ ảnh màu)
- 🤖 Xem xác suất từng chữ số theo thời gian thực

### Bật debug mode (khi dev)
```bash
FLASK_DEBUG=true python app.py
```

## 🧠 Kiến trúc mô hình CNN

| Layer | Output Shape | Params |
|-------|-------------|--------|
| RandomRotation + Translate + Zoom (augmentation) | (28, 28, 1) | 0 |
| Conv2D (32 filters, 3×3) + ReLU | (26, 26, 32) | 320 |
| BatchNormalization | (26, 26, 32) | 128 |
| MaxPooling2D (2×2) | (13, 13, 32) | 0 |
| Conv2D (64 filters, 3×3) + ReLU | (11, 11, 64) | 18,496 |
| BatchNormalization | (11, 11, 64) | 256 |
| MaxPooling2D (2×2) | (5, 5, 64) | 0 |
| Conv2D (64 filters, 3×3) + ReLU | (3, 3, 64) | 36,928 |
| Flatten | (576) | 0 |
| Dense (128) + ReLU | (128) | 73,856 |
| Dropout (0.4) | (128) | 0 |
| Dense (10) + Softmax | (10) | 1,290 |

**Tổng tham số:** ~131,274

## 📊 Kết quả

- **Test Accuracy:** ~99.2%+
- **Optimizer:** Adam
- **Loss:** Sparse Categorical Crossentropy
- **Epochs:** Tối đa 20 (EarlyStopping nếu không cải thiện)

## 🛠️ Công nghệ sử dụng

- **Python 3.10+**
- **TensorFlow >= 2.13** — Xây dựng & huấn luyện mô hình CNN
- **Flask** — Web framework cho API
- **NumPy** — Xử lý mảng số
- **Pillow** — Xử lý ảnh
- **OpenCV** — Xử lý ảnh nâng cao, phân tách chữ số
- **Matplotlib / Seaborn** — Trực quan hóa kết quả
- **scikit-learn** — Đánh giá mô hình

## ✅ Những lỗi đã được sửa

| # | Vấn đề | Trạng thái |
|---|--------|-----------|
| 1 | `index.html` đặt sai thư mục (phải trong `templates/`) | ✅ Đã sửa |
| 2 | Đường dẫn model tương đối gây `FileNotFoundError` | ✅ Đã sửa |
| 3 | `ImageDataGenerator` deprecated, thay bằng `tf.keras.layers` | ✅ Đã sửa |
| 4 | Lưu model định dạng `.h5` cũ, nay dùng `.keras` | ✅ Đã sửa |
| 5 | `debug=True` hardcode, nay dùng biến môi trường `FLASK_DEBUG` | ✅ Đã sửa |
| 6 | Upload nhiều số thiếu nút riêng trên giao diện | ✅ Đã thêm |
