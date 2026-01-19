# -*- coding: utf-8 -*-
"""
دوال مساعدة للمشروع
جميع التعليقات بالعربية والكود بالإنجليزية
"""
import os
import cv2

IMG_SIZE = (128, 128)

def ensure_dirs(classes, base_dir="data"):
    """تأكد من وجود مجلدات للـ classes"""
    os.makedirs(base_dir, exist_ok=True)
    for c in classes:
        os.makedirs(os.path.join(base_dir, c), exist_ok=True)

def find_largest_card_contour(frame):
    """
    محاولة العثور على أكبر شكل رباعي يشبه البطاقة داخل الإطار
    نعيد bounding box (x,y,w,h) أو None إن لم يوجد
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5,5), 0)
    edged = cv2.Canny(blur, 50, 150)

    contours, _ = cv2.findContours(edged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    contours = sorted(contours, key=cv2.contourArea, reverse=True)

    for cnt in contours[:8]:
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)
        area = cv2.contourArea(cnt)
        if len(approx) == 4 and area > 2000:
            x, y, w, h = cv2.boundingRect(approx)
            return (x, y, w, h)

    largest = contours[0]
    if cv2.contourArea(largest) > 2000:
        x, y, w, h = cv2.boundingRect(largest)
        return (x, y, w, h)

    return None
