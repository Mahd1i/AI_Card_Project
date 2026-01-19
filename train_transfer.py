# -*- coding: utf-8 -*-
"""
تدريب نموذج MobileNetV2 لتصنيف البطاقات
النسخة النهائية — تستخدم أي عدد epochs و batch من CMD
"""

import os
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.optimizers import Adam
import json
import argparse

print("✅ Python and TensorFlow ready")
print(f"TensorFlow version: {tf.__version__}")

def train_transfer(classes, epochs=30, batch_size=16, img_size=(224,224)):
    print("🔹 بدء تدريب النموذج المتقدم (MobileNetV2)...")

    os.makedirs("model", exist_ok=True)

    datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=15,
        width_shift_range=0.1,
        height_shift_range=0.1,
        shear_range=0.1,
        zoom_range=0.1,
        horizontal_flip=True,
        validation_split=0.2
    )

    data_dir = "data"
    for c in classes:
        if not os.path.exists(os.path.join(data_dir, c)):
            print(f"❌ المجلد {c} غير موجود في data/")
            return

    train_gen = datagen.flow_from_directory(
        data_dir,
        target_size=img_size,
        batch_size=batch_size,
        classes=classes,
        class_mode='categorical',
        subset='training',
        shuffle=True
    )

    val_gen = datagen.flow_from_directory(
        data_dir,
        target_size=img_size,
        batch_size=batch_size,
        classes=classes,
        class_mode='categorical',
        subset='validation',
        shuffle=True
    )

    base_model = MobileNetV2(weights='imagenet', include_top=False, input_shape=(img_size[0], img_size[1], 3))
    base_model.trainable = False

    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dropout(0.4)(x)
    predictions = Dense(len(classes), activation='softmax')(x)
    model = Model(inputs=base_model.input, outputs=predictions)

    model.compile(optimizer=Adam(learning_rate=0.0005),
                  loss='categorical_crossentropy', metrics=['accuracy'])
    print("✅ Model ready, starting training...")

    # التدريب الكامل
    model.fit(train_gen, validation_data=val_gen, epochs=epochs, batch_size=batch_size)

    model_path = os.path.join("model", "card_type_model.keras")
    model.save(model_path)
    print(f"✅ Model saved at {model_path}")

    label_path = os.path.join("model", "label_map.json")
    with open(label_path, "w", encoding="utf-8") as f:
        json.dump(classes, f, ensure_ascii=False, indent=4)
    print(f"✅ Classes saved at {label_path}")

    print("🎯 Training complete!")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train MobileNetV2 model for card classification")
    parser.add_argument("--epochs", type=int, default=30, help="Number of training epochs")
    parser.add_argument("--batch", type=int, default=16, help="Batch size for training")
    args = parser.parse_args()

    # أسماء الفئات الثابتة
    class_names = ["id_front", "id_back", "student_front", "student_back"]
    print("Classes:", class_names)

    train_transfer(class_names, epochs=args.epochs, batch_size=args.batch)
