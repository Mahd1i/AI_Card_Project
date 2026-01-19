# 🆔 AI Card Classification (MobileNetV2)
### مشروع تصنيف البطاقات الشخصية والجامعية باستخدام التعلم العميق

This project uses **Transfer Learning** via **MobileNetV2** to classify Egyptian/Arab ID cards and University IDs into four distinct categories.

## 🚀 Technical Highlights | ميزات تقنية
* **Architecture:** MobileNetV2 (Pre-trained on ImageNet).
* **Augmentation:** Uses `ImageDataGenerator` for robust training (rotations, shifts, zooms).
* **Dynamic Training:** Supports custom epochs and batch sizes via CLI arguments.
* **Output:** Generates a compressed `.keras` model and a JSON label map.

## 📊 Supported Classes | الفئات المدعومة
The model is trained to recognize:
1. `id_front` - بطاقة شخصية (وجه)
2. `id_back` - بطاقة شخصية (خلف)
3. `student_front` - بطاقة جامعية (وجه)
4. `student_back` - بطاقة جامعية (خلف)

## 🛠️ Installation & Training | التثبيت والتدريب

1. **Install Requirements:**
   ```bash
   pip install tensorflow opencv-python numpy
   ```

Training the Model: You can customize the training process directly from the terminal:

```bash
python train_transfer.py --epochs 30 --batch 16
```

Inference: Run main.py to test the model on new images.

## 📁 Files Description | وصف الملفات
- train_transfer.py: The core script using MobileNetV2 to train on your data.
- model/card_type_model.keras: The final trained weights.
- model/label_map.json: Mapping of class indices to human-readable names.

---

### ✅ ملاحظات تقنية على كودك (للفائدة):
1. **Dropout (0.4):** وضعك لطبقة Dropout بنسبة 40% ممتاز لمنع الـ **Overfitting**، خاصة وأنك تتعامل مع صور بطاقات قد تتشابه خلفياتها.
2. **Learning Rate (0.0005):** اختيار موفق جداً؛ ففي الـ Transfer Learning يفضل دائماً استخدام معدل تعلم صغير للحفاظ على الأوزان التي تعلمها الموديل مسبقاً من ImageNet.
3. **Validation Split (0.2):** تقسيم البيانات بنسبة 20% للاختبار هو المعيار الذهبي لضمان جودة النموذج.

### كيف ترفع التحديث الأخير؟
بما أنك أضفت أو عدلت ملفات، نفذ هذه الأوامر النهائية:
```bash
git add .
git commit -m "Update README and train_transfer script"
git push origin main
```
