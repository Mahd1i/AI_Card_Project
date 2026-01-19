# -*- coding: utf-8 -*-
"""
الملف الرئيسي لتشغيل أوامر المشروع:
collect / train / detect
"""
import argparse
from collect import collect_images
from train import train_model
from detect import run_detection

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["collect","train","detect"], help="Mode to run")
    parser.add_argument("--class", dest="class_name", help="Class name for collect mode")
    parser.add_argument("--classes", nargs=2, default=["id","student"], help="Two classes folder names")
    parser.add_argument("--max", type=int, default=200, help="Max images per class")
    parser.add_argument("--epochs", type=int, default=12, help="Epochs for training")
    parser.add_argument("--batch", type=int, default=16, help="Batch size for training")
    args = parser.parse_args()

    if args.mode=="collect":
        if not args.class_name:
            print("Provide --class CLASS_NAME for collect mode")
            return
        collect_images(args.class_name, max_images=args.max)
    elif args.mode=="train":
        train_model(args.classes, epochs=args.epochs, batch_size=args.batch)
    elif args.mode=="detect":
        run_detection(args.classes)

if __name__=="__main__":
    main()
