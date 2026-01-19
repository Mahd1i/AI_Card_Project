# -*- coding: utf-8 -*-
"""
كشف نوع البطاقة باستخدام النموذج المدرب (card_type_model.keras)
مع عرض مربع وتسمية على الصورة
"""

import tensorflow as tf
import numpy as np
import cv2
import json
import os

print("✅ Starting detection...")

# تحميل النموذج والملفات
model_path = "model/card_type_model.keras"
label_path = "model/label_map.json"

if not os.path.exists(model_path):
    print("❌ Model not found. Train it first using train_transfer.py")
    exit()

model = tf.keras.models.load_model(model_path)
with open(label_path, "r", encoding="utf-8") as f:
    classes = json.load(f)

print("✅ Model and labels loaded successfully.")
print(f"Classes: {classes}")

# دالة التنبؤ بنوع البطاقة
def predict_card(img):
    img_resized = cv2.resize(img, (224, 224))
    img_array = np.expand_dims(img_resized / 255.0, axis=0)
    predictions = model.predict(img_array, verbose=0)
    class_index = np.argmax(predictions[0])
    confidence = predictions[0][class_index]
    return classes[class_index], confidence

# فتح الكاميرا
cap = cv2.VideoCapture(1)
if not cap.isOpened():
    print("❌ Camera not found.")
    exit()

print("🎥 Camera is running — Press Q to quit")

while True:
    ret, frame = cap.read()
    if not ret:
        print("⚠️ Could not read frame.")
        break

    # التنبؤ
    label, confidence = predict_card(frame)
    text = f"{label} ({confidence*100:.1f}%)"

    # رسم مربع في منتصف الصورة
    h, w, _ = frame.shape
    box_w, box_h = int(w * 0.6), int(h * 0.6)
    x1, y1 = (w - box_w) // 2, (h - box_h) // 2
    x2, y2 = x1 + box_w, y1 + box_h

    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
    cv2.putText(frame, text, (x1 + 10, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    cv2.imshow("Card Detector", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print("👋 Detection finished.")
