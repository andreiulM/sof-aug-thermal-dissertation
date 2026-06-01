import argparse
import csv
import json
import logging
import os
import time
import threading
import psutil
import cv2
import numpy as np
from typing import Dict, Any

from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from rpi_pipeline.config import PipelineConfigRPi
from rpi_pipeline.pipeline import RPiThermalPipeline

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger("evaluate_rpi")


def get_cpu_temp():
    try:
        with open("/sys/class/thermal/thermal_zone0/temp", "r") as f:
            temp = float(f.read()) / 1000.0
        return temp
    except Exception:
        return 0.0


class ResourceMonitor:
    def __init__(self):
        self.keep_running = True
        self.cpu_percentages = []
        self.temps = []
        self.peak_ram_mb = 0.0
        self.process = psutil.Process(os.getpid())
        self.thread = threading.Thread(target=self._monitor)

    def start(self):
        self.keep_running = True
        self.thread.start()

    def stop(self):
        self.keep_running = False
        if self.thread.is_alive():
            self.thread.join()

    def _monitor(self):
        while self.keep_running:
            cpu_percent = psutil.cpu_percent(interval=0.1)
            self.cpu_percentages.append(cpu_percent)
            
            temp = get_cpu_temp()
            if temp > 0:
                self.temps.append(temp)
                
            ram_mb = self.process.memory_info().rss / (1024 * 1024)
            if ram_mb > self.peak_ram_mb:
                self.peak_ram_mb = ram_mb


def find_ncnn_models(base_dir="runs/detect", pattern="yolo26"):
    ncnn_models = []
    if not os.path.exists(base_dir):
        logger.warning("Directory %s does not exist. Scanning 'runs' instead.", base_dir)
        base_dir = "runs"

    for root, dirs, _ in os.walk(base_dir):
        for d in dirs:
            if d.endswith("_ncnn_model"):
                full_path = os.path.join(root, d)
                if pattern in full_path:
                    ncnn_models.append(full_path)
    return ncnn_models


def parse_yolo_labels(lbl_path, img_w, img_h):
    bboxes = []
    if not os.path.exists(lbl_path):
        return bboxes
    with open(lbl_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 5:
                xc, yc, bw, bh = [float(x) for x in parts[1:5]]
                bw_px, bh_px = bw * img_w, bh * img_h
                xmin_px = (xc * img_w) - (bw_px / 2.0)
                ymin_px = (yc * img_h) - (bh_px / 2.0)
                bboxes.append([float(xmin_px), float(ymin_px), float(bw_px), float(bh_px)])
    return bboxes


def run_evaluation(
    dataset_path: str,
    runs_dir: str,
    pattern: str,
    split: str,
    limit: int,
    mode: str,
    sahi_trigger_size: int,
    slice_width: int,
    slice_height: int,
    overlap: float,
    output_csv: str = None
) -> list:
    
    img_dir = os.path.join(dataset_path, "images", split)
    lbl_dir = os.path.join(dataset_path, "labels", split)

    if not os.path.exists(img_dir):
        logger.error("Image directory not found: %s", img_dir)
        return []

    models = find_ncnn_models(base_dir=runs_dir, pattern=pattern)
    if not models:
        logger.warning("No NCNN models found matching '%s' in %s", pattern, runs_dir)
        return []

    logger.info("Found %d models to evaluate: %s", len(models), models)

    img_files = sorted([f for f in os.listdir(img_dir) if f.endswith((".jpg", ".png"))])
    if limit > 0:
        img_files = img_files[: limit]

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    if output_csv is None:
        output_csv = f"rpi_evaluation_{mode}_{timestamp}.csv"

    fieldnames = [
        "model_name", "mode", "sahi_trigger", "slice_w", "slice_h", "overlap",
        "avg_latency_ms", "fps", "std_latency_ms", "sahi_latency_ms", "sahi_trigger_pct",
        "map_50", "map_50_95", "ap_small", "recall", "ar_small",
        "peak_ram_mb", "avg_cpu_pct", "avg_temp_c"
    ]
    
    all_results = []
    
    with open(output_csv, mode="w", newline="", encoding="utf-8") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()

        for model_path in models:
            # model_path is like .../yolo26n_thermal_sar/weights/best_ncnn_model
            # we want 'yolo26n_thermal_sar'
            model_name = os.path.basename(os.path.dirname(os.path.dirname(model_path)))
            logger.info("Evaluating Model: %s [Mode: %s]", model_name, mode)
            
            is_rtdetr = "rtdetr" in model_name.lower()
            
            config_kwargs = {
                "model_path": model_path,
                "model_device": "cpu",
                "sahi_trigger_size_px": sahi_trigger_size,
                "slice_width": slice_width,
                "slice_height": slice_height,
                "overlap_ratio": overlap,
            }
            
            if mode == "standard":
                config_kwargs["sahi_enabled"] = False
            elif mode == "adaptive":
                config_kwargs["sahi_enabled"] = True
            elif mode == "force_sahi":
                config_kwargs["sahi_enabled"] = True
                config_kwargs["sahi_trigger_size_px"] = 9999
                
            config = PipelineConfigRPi(**config_kwargs)

            coco_gt_dict = {"images": [], "annotations": [], "categories": [{"id": 0, "name": "Person"}]}
            coco_dt_list = []
            ann_id = 1
            
            latencies_standard = []
            latencies_sahi = []
            
            monitor = ResourceMonitor()
            monitor.start()

            with RPiThermalPipeline(config) as pipeline:
                for img_id, img_name in enumerate(img_files, start=1):
                    img_path = os.path.join(img_dir, img_name)
                    lbl_path = os.path.join(lbl_dir, os.path.splitext(img_name)[0] + ".txt")
                    
                    frame = cv2.imread(img_path)
                    if frame is None:
                        continue
                    h, w = frame.shape[:2]
                    
                    coco_gt_dict["images"].append(
                        {"id": int(img_id), "file_name": img_name, "width": int(w), "height": int(h)}
                    )
                    
                    gt_boxes = parse_yolo_labels(lbl_path, w, h)
                    for box in gt_boxes:
                        coco_gt_dict["annotations"].append({
                            "id": int(ann_id), "image_id": int(img_id), "category_id": 0,
                            "bbox": box, "area": box[2] * box[3], "iscrowd": 0
                        })
                        ann_id += 1

                    t0 = time.perf_counter()
                    res = pipeline.process_frame(frame)
                    latency = (time.perf_counter() - t0) * 1000.0
                    
                    if img_id > config.warmup_frames:
                        if res.mode == "sahi":
                            latencies_sahi.append(latency)
                        else:
                            latencies_standard.append(latency)
                            
                    for det in res.detections:
                        dx1, dy1, dx2, dy2 = [float(x) for x in det.bbox]
                        dw, dh = dx2 - dx1, dy2 - dy1
                        cls_id = int(det.class_id)
                        if is_rtdetr and cls_id != 0:
                            cls_id = 0
                        coco_dt_list.append({
                            "image_id": int(img_id), "category_id": cls_id,
                            "bbox": [float(dx1), float(dy1), float(dw), float(dh)],
                            "score": float(det.confidence)
                        })
                        
                    if img_id % 50 == 0:
                        logger.info("[%s] Processed %d/%d (Mode: %s)", model_name, img_id, len(img_files), res.mode)

            monitor.stop()

            all_lats = latencies_standard + latencies_sahi
            avg_latency = np.mean(all_lats) if all_lats else 0.0
            avg_std_latency = np.mean(latencies_standard) if latencies_standard else 0.0
            avg_sahi_latency = np.mean(latencies_sahi) if latencies_sahi else 0.0
            sahi_trigger_pct = (len(latencies_sahi) / len(all_lats)) * 100 if all_lats else 0.0

            peak_ram = monitor.peak_ram_mb
            avg_cpu = np.mean(monitor.cpu_percentages) if monitor.cpu_percentages else 0.0
            avg_temp = np.mean(monitor.temps) if monitor.temps else 0.0

            gt_json = f"tmp_gt_{mode}.json"
            dt_json = f"tmp_dt_{mode}.json"
            with open(gt_json, "w", encoding="utf-8") as f:
                json.dump(coco_gt_dict, f)
            with open(dt_json, "w", encoding="utf-8") as f:
                json.dump(coco_dt_list, f)

            try:
                if not coco_dt_list:
                    logger.warning("[%s] No detections made. Skipping metrics.", model_name)
                    row = {
                        "model_name": model_name, "mode": mode, "sahi_trigger": sahi_trigger_size,
                        "slice_w": slice_width, "slice_h": slice_height, "overlap": overlap,
                        "avg_latency_ms": f"{avg_latency:.2f}", "fps": f"{1000/avg_latency:.1f}" if avg_latency else "0",
                        "std_latency_ms": f"{avg_std_latency:.2f}", "sahi_latency_ms": f"{avg_sahi_latency:.2f}",
                        "sahi_trigger_pct": f"{sahi_trigger_pct:.1f}",
                        "map_50": "0.000", "map_50_95": "0.000", "ap_small": "0.000", 
                        "recall": "0.000", "ar_small": "0.000",
                        "peak_ram_mb": f"{peak_ram:.1f}", "avg_cpu_pct": f"{avg_cpu:.1f}", "avg_temp_c": f"{avg_temp:.1f}"
                    }
                else:
                    coco_gt = COCO(gt_json)
                    coco_dt = coco_gt.loadRes(dt_json)
                    coco_eval = COCOeval(coco_gt, coco_dt, "bbox")
                    coco_eval.evaluate()
                    coco_eval.accumulate()
                    coco_eval.summarize()
                    
                    st = coco_eval.stats
                    row = {
                        "model_name": model_name, "mode": mode, "sahi_trigger": sahi_trigger_size,
                        "slice_w": slice_width, "slice_h": slice_height, "overlap": overlap,
                        "avg_latency_ms": f"{avg_latency:.2f}", "fps": f"{1000/avg_latency:.1f}" if avg_latency else "0",
                        "std_latency_ms": f"{avg_std_latency:.2f}", "sahi_latency_ms": f"{avg_sahi_latency:.2f}",
                        "sahi_trigger_pct": f"{sahi_trigger_pct:.1f}",
                        "map_50": f"{st[1]:.3f}" if len(st)>1 else "0", 
                        "map_50_95": f"{st[0]:.3f}" if len(st)>0 else "0", 
                        "ap_small": f"{st[3]:.3f}" if len(st)>3 else "0", 
                        "recall": f"{st[8]:.3f}" if len(st)>8 else "0", 
                        "ar_small": f"{st[9]:.3f}" if len(st)>9 else "0",
                        "peak_ram_mb": f"{peak_ram:.1f}", "avg_cpu_pct": f"{avg_cpu:.1f}", "avg_temp_c": f"{avg_temp:.1f}"
                    }

                writer.writerow(row)
                all_results.append(row)
                
                logger.info(
                    "RESULT [%s | %s]: FPS=%.1f, mAP@50=%.3f, AP_small=%.3f, RAM=%.1fMB, Temp=%.1fC",
                    model_name, mode, 1000/max(1e-5, avg_latency), 
                    float(row['map_50']), float(row['ap_small']), peak_ram, avg_temp
                )
            finally:
                for tmp_file in [gt_json, dt_json]:
                    if os.path.exists(tmp_file):
                        os.remove(tmp_file)

    logger.info("Evaluation complete. Results saved to %s", output_csv)
    return all_results

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="wisard_dataset")
    parser.add_argument("--runs_dir", type=str, default="runs/detect")
    parser.add_argument("--pattern", type=str, default="yolo")
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--mode", type=str, choices=["standard", "adaptive", "force_sahi"], default="adaptive")
    parser.add_argument("--sahi_trigger", type=int, default=60)
    parser.add_argument("--slice_w", type=int, default=384)
    parser.add_argument("--slice_h", type=int, default=320)
    parser.add_argument("--overlap", type=float, default=0.25)
    parser.add_argument("--output_csv", type=str, default=None)
    args = parser.parse_args()
    
    run_evaluation(
        dataset_path=args.dataset,
        runs_dir=args.runs_dir,
        pattern=args.pattern,
        split=args.split,
        limit=args.limit,
        mode=args.mode,
        sahi_trigger_size=args.sahi_trigger,
        slice_width=args.slice_w,
        slice_height=args.slice_h,
        overlap=args.overlap,
        output_csv=args.output_csv
    )
