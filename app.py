from flask import Flask, request, jsonify, render_template
import numpy as np
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
import tensorflow as tf
from PIL import Image, ImageOps
import cv2
import io
import base64
import logging

logging.basicConfig(level=logging.INFO)

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "digit_model.keras")

if not os.path.exists(MODEL_PATH):
    MODEL_PATH = os.path.join(BASE_DIR, "digit_model.h5")
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            "Không tìm thấy model! Chạy train_model.py trước.\n"
            f"Đã tìm tại: {BASE_DIR}"
        )

logging.info(f"✅ Đang load model từ: {MODEL_PATH}")
model = tf.keras.models.load_model(MODEL_PATH)
logging.info("✅ Load model thành công!")


@app.route("/")
def index():
    return render_template("index.html")


def preprocess_single_digit(image_pil):
    bbox = image_pil.getbbox()
    if bbox:
        image_pil = image_pil.crop(bbox)

    width, height = image_pil.size
    max_side = max(width, height)
    canvas_size = int(max_side * 1.4)
    offset_x = (canvas_size - width) // 2
    offset_y = (canvas_size - height) // 2

    final_image = Image.new("L", (canvas_size, canvas_size), 0)
    final_image.paste(image_pil, (offset_x, offset_y))
    final_image = final_image.resize((28, 28), Image.Resampling.LANCZOS)

    img_array = np.array(final_image).astype('float32') / 255.0
    img_array = img_array.reshape(1, 28, 28, 1)
    return img_array


def segment_digits(binary_image_np):
    contours, _ = cv2.findContours(
        binary_image_np, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    if not contours:
        return []

    img_h, img_w = binary_image_np.shape
    min_area = (img_h * img_w) * 0.001
    min_height = img_h * 0.08

    bboxes = []
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        area = w * h
        if area >= min_area and h >= min_height:
            bboxes.append((x, y, w, h))

    if not bboxes:
        return []

    bboxes = merge_close_bboxes(bboxes, img_w)
    bboxes.sort(key=lambda b: b[0])
    return bboxes


def merge_close_bboxes(bboxes, img_width):
    if len(bboxes) <= 1:
        return bboxes

    bboxes.sort(key=lambda b: b[0])
    merged = [bboxes[0]]
    merge_threshold = img_width * 0.02

    for i in range(1, len(bboxes)):
        x, y, w, h = bboxes[i]
        mx, my, mw, mh = merged[-1]
        if x <= mx + mw + merge_threshold:
            new_x = min(mx, x)
            new_y = min(my, y)
            new_x2 = max(mx + mw, x + w)
            new_y2 = max(my + mh, y + h)
            merged[-1] = (new_x, new_y, new_x2 - new_x, new_y2 - new_y)
        else:
            merged.append((x, y, w, h))

    return merged


def preprocess_colored_image(image):
    if image.mode == 'RGBA':
        bg = Image.new('RGB', image.size, (255, 255, 255))
        bg.paste(image, mask=image.split()[3])
        image = bg
    elif image.mode != 'RGB':
        image = image.convert('RGB')

    img_cv = np.array(image)
    gray = cv2.cvtColor(img_cv, cv2.COLOR_RGB2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    _, otsu = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    white_ratio = np.sum(otsu > 0) / otsu.size

    if white_ratio < 0.01 or white_ratio > 0.95:
        binary = cv2.adaptiveThreshold(
            blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV, 11, 2
        )
    else:
        binary = otsu

    if np.sum(binary > 0) / binary.size > 0.5:
        binary = cv2.bitwise_not(binary)

    kernel = np.ones((2, 2), np.uint8)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=1)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=1)

    return Image.fromarray(binary)


def predict_from_binary(binary_np):
    """Tự động nhận diện 1 hoặc nhiều chữ số — dùng chung cho cả vẽ tay và upload."""
    bboxes = segment_digits(binary_np)
    if not bboxes:
        return None

    results = []
    for (x, y, w, h) in bboxes:
        digit_crop = Image.fromarray(binary_np[y:y+h, x:x+w])
        img_array = preprocess_single_digit(digit_crop)

        prediction = model.predict(img_array, verbose=0)
        digit = int(np.argmax(prediction))
        confidence = float(np.max(prediction)) * 100

        results.append({
            "digit": digit,
            "confidence": round(confidence, 2),
            "bbox": {"x": int(x), "y": int(y), "w": int(w), "h": int(h)},
            "probabilities": prediction[0].tolist()
        })

    full_number = "".join(str(r["digit"]) for r in results)
    avg_confidence = sum(r["confidence"] for r in results) / len(results)
    count = len(results)

    return {
        "full_number": full_number,
        "digits": results,
        "count": count,
        "avg_confidence": round(avg_confidence, 2),
        # Nếu chỉ 1 số thì trả thêm probabilities để hiện biểu đồ xác suất
        "probabilities": results[0]["probabilities"] if count == 1 else None
    }


# ============================================================
# ✅ 1 ENDPOINT DUY NHẤT cho vẽ tay — tự động 1 hoặc nhiều số
# ============================================================
@app.route("/predict-auto", methods=["POST"])
def predict_auto():
    data = request.json.get("image", None)
    if not data:
        return jsonify({"error": "No image data"}), 400

    try:
        image_data = base64.b64decode(data.split(",")[1])
        image = Image.open(io.BytesIO(image_data)).convert("L")

        if np.mean(np.array(image)) > 127:
            image = ImageOps.invert(image)

        img_np = np.array(image)
        _, binary = cv2.threshold(img_np, 30, 255, cv2.THRESH_BINARY)

        result = predict_from_binary(binary)
        if not result:
            return jsonify({"error": "Không tìm thấy chữ số nào"}), 400

        logging.info(f"predict-auto: {result['full_number']} ({result['count']} số)")
        return jsonify(result)

    except Exception as e:
        logging.error(f"predict_auto error: {e}")
        return jsonify({"error": str(e)}), 500


# ============================================================
# ✅ 1 ENDPOINT DUY NHẤT cho upload ảnh — tự động 1 hoặc nhiều số
# ============================================================
@app.route("/upload-auto", methods=["POST"])
def upload_auto():
    if 'file' not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    file = request.files['file']
    if file.filename == '':
        return jsonify({"error": "No file selected"}), 400

    try:
        image = Image.open(file.stream)
        logging.info(f"Upload: mode={image.mode}, size={image.size}")

        processed = preprocess_colored_image(image)
        binary_np = np.array(processed)

        result = predict_from_binary(binary_np)
        if not result:
            return jsonify({"error": "Không tìm thấy chữ số nào trong ảnh"}), 400

        # Tạo preview
        preview_pil = processed.resize(
            (min(processed.width, 560), min(processed.height, 280)),
            Image.Resampling.LANCZOS
        )
        buf = io.BytesIO()
        preview_pil.save(buf, format='PNG')
        result["preview"] = f"data:image/png;base64,{base64.b64encode(buf.getvalue()).decode('utf-8')}"

        logging.info(f"upload-auto: {result['full_number']} ({result['count']} số)")
        return jsonify(result)

    except Exception as e:
        logging.error(f"upload_auto error: {e}")
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    debug_mode = os.environ.get("FLASK_DEBUG", "false").lower() == "true"
    app.run(debug=debug_mode, host="0.0.0.0", port=5002)

