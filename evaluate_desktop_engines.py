import os
import glob
import time
import json
import cv2
import pandas as pd
from ultralytics import YOLO, RTDETR
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

# Config
# ENGINES_DIR = "desktop_engines/batch_1"
ENGINES_DIR = "desktop_engines/rtdetr_fp16/batch_1"
DATA_DIR = "wisard_dataset"
IMGSZ = 640


def parse_yolo_labels(label_path, img_w, img_h):
    boxes = []
    if not os.path.exists(label_path):
        return boxes
    with open(label_path, "r") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 5:
                # YOLO format: class cx cy w h (normalized)
                c_id = int(parts[0])
                cx = float(parts[1]) * img_w
                cy = float(parts[2]) * img_h
                w = float(parts[3]) * img_w
                h = float(parts[4]) * img_h
                x = cx - w / 2
                y = cy - h / 2
                boxes.append([x, y, w, h, c_id])
    return boxes


def run_benchmarks(engine_path=None, engines_dir=None):
    if engine_path:
        if not os.path.exists(engine_path):
            print(f"[ERROR] Engine file not found: {engine_path}")
            return
        engine_files = [engine_path]
    else:
        target_dir = engines_dir or ENGINES_DIR
        engine_files = glob.glob(os.path.join(target_dir, "*.engine"))

    if not engine_files:
        print(f"No engines found.")
        return

    print(f"Found {len(engine_files)} engines to evaluate.")

    img_dir = os.path.join(DATA_DIR, "images", "test")
    lbl_dir = os.path.join(DATA_DIR, "labels", "test")

    img_files = sorted([f for f in os.listdir(img_dir) if f.endswith((".jpg", ".png"))])

    # Pre-build ground truth JSON since it's the same for all engines
    coco_gt_dict = {
        "images": [],
        "annotations": [],
        "categories": [{"id": 0, "name": "Person"}],
    }

    print("Building ground-truth COCO annotations...")
    annotation_id = 1
    for img_id, img_name in enumerate(img_files, start=1):
        img_path = os.path.join(img_dir, img_name)
        lbl_path = os.path.join(lbl_dir, os.path.splitext(img_name)[0] + ".txt")

        frame = cv2.imread(img_path)
        if frame is None:
            continue
        img_h, img_w = frame.shape[:2]

        coco_gt_dict["images"].append(
            {"id": img_id, "file_name": img_name, "width": img_w, "height": img_h}
        )

        gt_boxes = parse_yolo_labels(lbl_path, img_w, img_h)
        for box in gt_boxes:
            x, y, w, h, c_id = box
            coco_gt_dict["annotations"].append(
                {
                    "id": annotation_id,
                    "image_id": img_id,
                    "category_id": c_id,
                    "bbox": [x, y, w, h],
                    "area": w * h,
                    "iscrowd": 0,
                }
            )
            annotation_id += 1

    gt_json_path = "temp_gt.json"
    with open(gt_json_path, "w") as f:
        json.dump(coco_gt_dict, f)

    coco_gt = COCO(gt_json_path)

    results_list = []

    for engine_path in sorted(engine_files):
        engine_name = os.path.basename(engine_path)
        print("\n" + "=" * 50)
        print(f"EVALUATING ENGINE natively with PyCoco: {engine_name}")
        print("=" * 50)

        try:
            if "rtdetr" in engine_name.lower():
                model = RTDETR(engine_path)
            else:
                model = YOLO(engine_path)

            # Warmup
            dummy = cv2.imread(os.path.join(img_dir, img_files[0]))
            for _ in range(5):
                model.predict(dummy, imgsz=IMGSZ, conf=0.05, verbose=False)

            coco_dt_list = []
            total_latency_ms = 0.0

            for img_id, img_name in enumerate(img_files, start=1):
                img_path = os.path.join(img_dir, img_name)
                frame = cv2.imread(img_path)

                t0 = time.perf_counter()
                results = model.predict(frame, imgsz=IMGSZ, conf=0.05, verbose=False)
                latency_ms = (time.perf_counter() - t0) * 1000.0
                total_latency_ms += latency_ms

                if len(results) > 0:
                    for box in results[0].boxes:
                        x1, y1, x2, y2 = box.xyxy[0].tolist()
                        conf = float(box.conf[0])
                        cls_id = int(box.cls[0])

                        # FIX for RT-DETR TRT Class ID corruption bug (same fix used on Jetson)
                        cls_id = 0

                        coco_dt_list.append(
                            {
                                "image_id": img_id,
                                "category_id": cls_id,
                                "bbox": [x1, y1, x2 - x1, y2 - y1],
                                "score": conf,
                            }
                        )

            avg_latency = total_latency_ms / len(img_files)

            dt_json_path = f"temp_dt_{engine_name}.json"
            with open(dt_json_path, "w") as f:
                json.dump(coco_dt_list, f)

            coco_dt = coco_gt.loadRes(dt_json_path)
            coco_eval = COCOeval(coco_gt, coco_dt, "bbox")
            coco_eval.evaluate()
            coco_eval.accumulate()
            coco_eval.summarize()

            # Extract exactly the metrics pipeline_benchmark.py expects
            map50 = coco_eval.stats[1] if len(coco_eval.stats) > 1 else 0.0
            map50_95 = coco_eval.stats[0] if len(coco_eval.stats) > 0 else 0.0
            ar_100 = coco_eval.stats[8] if len(coco_eval.stats) > 8 else 0.0
            recall50 = (
                coco_eval.eval["recall"][0, 0, 0, 2]
                if coco_eval.eval is not None
                else 0.0
            )

            fps = 1000.0 / avg_latency if avg_latency > 0 else 0.0

            res_dict = {
                "Model": engine_name,
                "Model mAP@0.50": map50,
                "Model Recall (AR)": ar_100,
                "Model Recall@0.50": recall50,
                "mAP@50-95": map50_95,
                "Latency (ms)": avg_latency,
                "FPS": fps,
            }
            results_list.append(res_dict)
            print(
                f"Result for {engine_name}: mAP50 = {map50:.4f}, AR@100 = {ar_100:.4f}, Latency = {avg_latency:.2f}ms"
            )

        except Exception as e:
            print(f"Failed to evaluate {engine_name}: {e}")

    if results_list:
        df = pd.DataFrame(results_list)
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        output_csv = f"desktop_engines_pycoco_{timestamp}.csv"
        df.to_csv(output_csv, index=False)
        print("\n" + "#" * 50)
        print("PYCOCO BENCHMARK COMPLETE (Apples-to-Apples)")
        print("#" * 50)
        print(df.to_string(index=False))
        print(f"\nSaved apples-to-apples results to: {output_csv}")

    # Cleanup temp JSON
    if os.path.exists("temp_gt.json"):
        os.remove("temp_gt.json")
    for f in glob.glob("temp_dt_*.json"):
        os.remove(f)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Evaluate desktop engines on COCO metrics.")
    parser.add_argument("--engine", type=str, default=None, 
                        help="Path to a single specific .engine file to evaluate.")
    parser.add_argument("--engines-dir", type=str, default=None,
                        help="Custom directory to find .engine files (defaults to desktop_engines/rtdetr_fp16/batch_1).")
    
    args = parser.parse_args()
    run_benchmarks(engine_path=args.engine, engines_dir=args.engines_dir)
