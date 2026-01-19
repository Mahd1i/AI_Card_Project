# -*- coding: utf-8 -*-
"""
جمع الصور من الكاميرا وحفظها في مجلد data/<class>
تعليقات بالعربية
"""
import os
import cv2
from utils import ensure_dirs

def collect_images(class_name, max_images=200):
    """جمع الصور من الكاميرا ووضعها في data/<class_name>"""
    ensure_dirs([class_name])
    target_dir = os.path.join("data", class_name)
    existing = [int(os.path.splitext(f)[0]) for f in os.listdir(target_dir) if f.endswith(".jpg") and f.split(".")[0].isdigit()]
    start_idx = max(existing) + 1 if existing else 0

    cam = cv2.VideoCapture(0)
    if not cam.isOpened():
        print("Error: Cannot open camera")
        return

    count = start_idx
    print("Press 's' to save image, 'q' to quit. Collecting into:", target_dir)
    while True:
        ret, frame = cam.read()
        if not ret:
            print("Failed to read from camera.")
            break

        display = frame.copy()
        cv2.putText(display, f"Class: {class_name}  Count: {count - start_idx}", (10,30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)
        cv2.imshow("Collect Images", display)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('s'):
            path = os.path.join(target_dir, f"{count}.jpg")
            cv2.imwrite(path, frame)
            print("Saved:", path)
            count += 1
            if (count - start_idx) >= max_images:
                print("Reached max_images =", max_images)
                break
        elif key == ord('q'):
            break

    cam.release()
    cv2.destroyAllWindows()
    print("Collection finished for", class_name)

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--class", dest="class_name", required=True, help="Class name for collect mode")
    parser.add_argument("--max", type=int, default=200, help="Max images to collect")
    args = parser.parse_args()
    collect_images(args.class_name, max_images=args.max)
