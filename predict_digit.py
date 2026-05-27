import numpy as np
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import tensorflow as tf
from tensorflow.keras import datasets

# ✅ FIX: Dùng đường dẫn tuyệt đối, hỗ trợ cả .keras và .h5
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(BASE_DIR, "digit_model.keras")
if not os.path.exists(MODEL_PATH):
    MODEL_PATH = os.path.join(BASE_DIR, "digit_model.h5")
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            "Không tìm thấy model! Hãy chạy train_model.py trước."
        )

print(f"📂 Load model: {MODEL_PATH}")
model = tf.keras.models.load_model(MODEL_PATH)

# Load dataset
(_, _), (x_test, y_test) = datasets.mnist.load_data()
x_test = x_test / 255.0
x_test = x_test.reshape(-1, 28, 28, 1)

# Đoán 5 ảnh
print("\n🔍 Dự đoán 5 ảnh từ tập test:\n")
for i in range(5):
    img = x_test[i]
    prediction = model.predict(img.reshape(1, 28, 28, 1), verbose=0)
    predicted = np.argmax(prediction)
    confidence = float(np.max(prediction)) * 100
    actual = y_test[i]
    status = '✅' if predicted == actual else '❌'
    print(f"Ảnh {i+1}: Thực tế = {actual} | AI đoán = {predicted} ({confidence:.1f}%) {status}")
