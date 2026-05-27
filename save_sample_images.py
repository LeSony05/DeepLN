import os
import numpy as np
from tensorflow.keras import datasets
from PIL import Image

# 1. Tạo thư mục chứa ảnh mẫu nếu chưa có
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
output_dir = os.path.join(BASE_DIR, "mnist_samples")
os.makedirs(output_dir, exist_ok=True)

# 2. Tải dataset MNIST
print("⏳ Đang load dataset MNIST...")
(x_train, y_train), _ = datasets.mnist.load_data()

# 3. Tìm và lưu mỗi chữ số từ 0 đến 9 một ảnh mẫu
print("⏳ Đang chuyển đổi và lưu các ảnh mẫu dưới dạng file PNG...")
saved_digits = set()

for i in range(len(x_train)):
    digit = y_train[i]
    if digit not in saved_digits:
        # Lấy mảng ảnh (28x28)
        img_array = x_train[i]
        
        # Chuyển sang ảnh PIL
        img = Image.fromarray(img_array.astype('uint8'), mode='L')
        
        # Lưu file PNG
        filename = f"sample_digit_{digit}.png"
        filepath = os.path.join(output_dir, filename)
        img.save(filepath)
        
        print(f"✅ Đã lưu: {filepath}")
        saved_digits.add(digit)
        
    # Dừng lại khi đã lưu đủ 10 chữ số từ 0 đến 9
    if len(saved_digits) == 10:
        break

print(f"\n🎉 Hoàn thành! Toàn bộ 10 ảnh mẫu đã được lưu trong thư mục: {output_dir}")
print("👉 Bạn có thể mở Finder và vào thư mục 'mnist_samples' để xem trực tiếp các file ảnh này.")
