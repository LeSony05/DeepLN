import numpy as np
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import tensorflow as tf
from tensorflow.keras import datasets
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# ========================
# 1. Load model & dataset
# ✅ FIX: Dùng đường dẫn tuyệt đối, hỗ trợ cả .keras và .h5
# ========================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(BASE_DIR, "digit_model.keras")
if not os.path.exists(MODEL_PATH):
    MODEL_PATH = os.path.join(BASE_DIR, "digit_model.h5")
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            "Không tìm thấy model! Hãy chạy train_model.py trước."
        )

print(f"📂 Đang load model: {MODEL_PATH}")
model = tf.keras.models.load_model(MODEL_PATH)

(_, _), (x_test, y_test) = datasets.mnist.load_data()
x_test = x_test.astype('float32') / 255.0
x_test = x_test.reshape(-1, 28, 28, 1)

print(f"📋 Đánh giá trên {len(x_test)} ảnh test\n")

# ========================
# 2. Đánh giá tổng thể
# ========================
test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
print(f"✅ Test Accuracy: {test_acc:.4f} ({test_acc*100:.2f}%)")
print(f"📉 Test Loss:     {test_loss:.4f}\n")

# ========================
# 3. Dự đoán toàn bộ test set
# ========================
y_pred_probs = model.predict(x_test, verbose=0)
y_pred = np.argmax(y_pred_probs, axis=1)

# ========================
# 4. Classification Report
# ========================
print("=" * 55)
print("📊 CLASSIFICATION REPORT")
print("=" * 55)
target_names = [f"Số {i}" for i in range(10)]
print(classification_report(y_test, y_pred, target_names=target_names))

# ========================
# 5. Confusion Matrix
# ========================
cm = confusion_matrix(y_test, y_pred)

fig, ax = plt.subplots(figsize=(10, 8))
sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=range(10),
    yticklabels=range(10),
    ax=ax,
    linewidths=0.5,
    square=True
)
ax.set_title('Confusion Matrix - Nhận Diện Chữ Số', fontsize=16, fontweight='bold', pad=15)
ax.set_xlabel('Dự đoán (Predicted)', fontsize=13)
ax.set_ylabel('Thực tế (Actual)', fontsize=13)

plt.tight_layout()
cm_path = os.path.join(BASE_DIR, 'confusion_matrix.png')
plt.savefig(cm_path, dpi=150)
print(f"📊 Đã lưu Confusion Matrix → {cm_path}")
plt.show()

# ========================
# 6. Hiển thị các ảnh bị đoán sai
# ========================
wrong_indices = np.where(y_pred != y_test)[0]
print(f"\n❌ Số ảnh bị đoán sai: {len(wrong_indices)} / {len(y_test)} ({len(wrong_indices)/len(y_test)*100:.2f}%)")

if len(wrong_indices) > 0:
    fig, axes = plt.subplots(2, 5, figsize=(14, 6))
    fig.suptitle('Các ảnh bị đoán sai (tối đa 10 ảnh)', fontsize=14, fontweight='bold')

    for i, ax in enumerate(axes.flat):
        if i < len(wrong_indices) and i < 10:
            idx = wrong_indices[i]
            ax.imshow(x_test[idx].reshape(28, 28), cmap='gray')
            confidence = np.max(y_pred_probs[idx]) * 100
            ax.set_title(
                f"Thực tế: {y_test[idx]}\nAI đoán: {y_pred[idx]} ({confidence:.1f}%)",
                fontsize=10,
                color='red'
            )
        ax.axis('off')

    plt.tight_layout()
    wrong_path = os.path.join(BASE_DIR, 'wrong_predictions.png')
    plt.savefig(wrong_path, dpi=150)
    print(f"📊 Đã lưu ảnh đoán sai → {wrong_path}")
    plt.show()
