import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import tensorflow as tf
from tensorflow.keras import datasets, layers, models
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import numpy as np

# ========================
# 1. Load dataset
# ========================
(x_train, y_train), (x_test, y_test) = datasets.mnist.load_data()

# ========================
# 2. Chuẩn hóa dữ liệu
# ========================
x_train = x_train.astype('float32') / 255.0
x_test  = x_test.astype('float32')  / 255.0

# ========================
# 3. Reshape cho CNN (28, 28, 1)
# ========================
x_train = x_train.reshape(-1, 28, 28, 1)
x_test  = x_test.reshape(-1, 28, 28, 1)

# ========================
# 4. Tách validation (10%)
# ========================
x_train, x_val, y_train, y_val = train_test_split(
    x_train, y_train, test_size=0.1, random_state=42
)

print(f"Train:      {x_train.shape}")   # 54,000
print(f"Validation: {x_val.shape}")     # 6,000
print(f"Test:       {x_test.shape}")    # 10,000

# ========================
# 5. Build CNN model
# ✅ FIX: Dùng tf.keras.layers augmentation thay vì ImageDataGenerator (deprecated)
# ========================
data_augmentation = tf.keras.Sequential([
    layers.RandomRotation(0.1),
    layers.RandomTranslation(height_factor=0.1, width_factor=0.1),
    layers.RandomZoom(0.1),
], name="data_augmentation")

model = models.Sequential([
    # Augmentation (chỉ active khi training=True)
    data_augmentation,

    # Block 1
    layers.Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)),
    layers.BatchNormalization(),
    layers.MaxPooling2D((2, 2)),

    # Block 2
    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.BatchNormalization(),
    layers.MaxPooling2D((2, 2)),

    # Block 3
    layers.Conv2D(64, (3, 3), activation='relu'),

    # Classifier
    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.4),
    layers.Dense(10, activation='softmax')
])

model.summary()

# ========================
# 6. Compile
# ========================
model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# ========================
# 7. Callbacks
# ========================
callbacks = [
    EarlyStopping(
        monitor='val_loss',
        patience=5,
        restore_best_weights=True,
        verbose=1
    ),
    ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=3,
        min_lr=1e-6,
        verbose=1
    )
]

# ========================
# 8. Train
# ========================
history = model.fit(
    x_train, y_train,
    batch_size=64,
    epochs=20,
    validation_data=(x_val, y_val),
    callbacks=callbacks
)

# ========================
# 9. Đánh giá trên Test
# ========================
test_loss, test_acc = model.evaluate(x_test, y_test)
print(f"\n✅ Test accuracy: {test_acc:.4f}")
print(f"📉 Test loss:     {test_loss:.4f}")

# ========================
# 10. Lưu model
# ✅ FIX: Lưu định dạng .keras (chuẩn mới) thay vì .h5 (cũ/deprecated)
#    Đồng thời lưu thêm .h5 để tương thích ngược nếu cần
# ========================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

keras_path = os.path.join(BASE_DIR, "digit_model.keras")
model.save(keras_path)
print(f"💾 Đã lưu model (định dạng mới) → {keras_path}")

# Lưu thêm .h5 để tương thích ngược
h5_path = os.path.join(BASE_DIR, "digit_model.h5")
model.save(h5_path)
print(f"💾 Đã lưu model (tương thích cũ) → {h5_path}")

# ========================
# 11. Vẽ biểu đồ Training History
# ========================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

ax1.plot(history.history['accuracy'], label='Train Accuracy', linewidth=2)
ax1.plot(history.history['val_accuracy'], label='Validation Accuracy', linewidth=2)
ax1.set_title('Model Accuracy', fontsize=14, fontweight='bold')
ax1.set_xlabel('Epoch')
ax1.set_ylabel('Accuracy')
ax1.legend(fontsize=11)
ax1.grid(True, alpha=0.3)

ax2.plot(history.history['loss'], label='Train Loss', linewidth=2)
ax2.plot(history.history['val_loss'], label='Validation Loss', linewidth=2)
ax2.set_title('Model Loss', fontsize=14, fontweight='bold')
ax2.set_xlabel('Epoch')
ax2.set_ylabel('Loss')
ax2.legend(fontsize=11)
ax2.grid(True, alpha=0.3)

plt.tight_layout()
out_path = os.path.join(BASE_DIR, 'training_history.png')
plt.savefig(out_path, dpi=150)
print(f"📊 Đã lưu biểu đồ → {out_path}")
plt.show()
