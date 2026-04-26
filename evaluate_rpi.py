import os
import time
import cv2
import argparse
import logging
import json
import csv
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from rpi_pipeline.config import PipelineConfigRPi
from rpi_pipeline.pipeline import RPiThermalPipeline

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger("evaluate_rpi")

def find_ncnn_models(base_dir="runs", pattern="yolo26n"):
    ncnn_models = []
    if not os.path.exists(base_dir):
        return []
    
    for root, dirs, files in os.walk(base_dir):
        for d in dirs:
            if pattern in d and d.endswith("_ncnn_model"):
                ncnn_models.append(os.path.join(root, d))
    return ncnn_models

def evaluate_rpi(args):
    img_dir = os.path.join(args.dataset, "images", args.split)
    lbl_dir = os.path.join(args.dataset, "labels", args.split)
    
    if not os.path.exists(img_dir):
        logger.error(f"Image directory not found: {img_dir}")
        return
        
    models = find_ncnn_models(pattern=args.pattern)
    if not models:
        logger.warning(f"No NCNN models found matching '{args.pattern}' in runs/")
        return
        
    logger.info(f"Found {len(models)} models to evaluate: {models}")
    
    img_files = [f for f in os.listdir(img_dir) if f.endswith(('.jpg', '.png'))]
    if args.limit > 0:
        img_files = img_files[:args.limit]
        
    results_csv = "rpi_evaluation_results.csv"
    with open(results_csv, mode='w', newline='') as csvfile:
        fieldnames = ['model_name', 'avg_latency_ms', 'fps', 'mAP_50', 'mAP_50_95']
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()

        for model_path in models:
            model_name = os.path.basename(model_path)
            logger.info(f"--- Evaluating Model: {model_name} ---")
            
            config = PipelineConfigRPi(
                model_path=model_path,
                model_device='cpu'
            )
            
            coco_gt_dict = {"images": [], "annotations": [], "categories": [{"id": 0, "name": "Person"}]}
            coco_dt_list = []
            ann_id = 1
            total_ms = 0.0
            processed_count = 0

            with RPiThermalPipeline(config) as pipeline:
                for img_id, img_name in enumerate(img_files, start=1):
                    img_path = os.path.join(img_dir, img_name)
                    lbl_path = os.path.join(lbl_dir, os.path.splitext(img_name)[0] + ".txt")
                    
                    frame = cv2.imread(img_path)
                    if frame is None: continue
                    h, w = frame.shape[:2]
                    
                    coco_gt_dict["images"].append({"id": img_id, "file_name": img_name, "width": w, "height": h})
                    
                    if os.path.exists(lbl_path):
                        with open(lbl_path, "r") as f:
                            for line in f:
                                parts = line.strip().split()
                                if len(parts) >= 5:
                                    xc, yc, bw, bh = [float(x) for x in parts[1:5]]
                                    bw_px, bh_px = bw * w, bh * h
                                    xmin_px = (xc * w) - (bw_px / 2.0)
                                    ymin_px = (yc * h) - (bh_px / 2.0)
                                    coco_gt_dict["annotations"].append({
                                        "id": ann_id, "image_id": img_id, "category_id": 0,
                                        "bbox": [xmin_px, ymin_px, bw_px, bh_px], "area": bw_px * bh_px, "iscrowd": 0
                                    })
                                    ann_id += 1
                    
                    t0 = time.time()
                    res = pipeline.process_frame(frame)
                    latency = (time.time() - t0) * 1000.0
                    
                    if img_id > config.warmup_frames:
                        total_ms += latency
                        processed_count += 1
                        
                    for det in res.detections:
                        dx1, dy1, dx2, dy2 = det.bbox
                        dw, dh = dx2 - dx1, dy2 - dy1
                        coco_dt_list.append({
                            "image_id": img_id, "category_id": det.class_id,
                            "bbox": [dx1, dy1, dw, dh], "score": det.confidence
                        })
                        
                    if img_id % 50 == 0:
                        logger.info(f"[{model_name}] Processed {img_id}/{len(img_files)}")

            avg_latency = total_ms / max(1, processed_count)
            
            with open("tmp_gt.json", "w") as f: json.dump(coco_gt_dict, f)
            with open("tmp_dt.json", "w") as f: json.dump(coco_dt_list, f)
                
            try:
                coco_gt = COCO("tmp_gt.json")
                coco_dt = coco_gt.loadRes("tmp_dt.json")
                coco_eval = COCOeval(coco_gt, coco_dt, 'bbox')
                coco_eval.evaluate()
                coco_eval.accumulate()
                coco_eval.summarize()
                
                mAP_50_95 = coco_eval.stats[0]
                mAP_50 = coco_eval.stats[1]
                
                writer.writerow({
                    'model_name': model_name,
                    'avg_latency_ms': f"{avg_latency:.2f}",
                    'fps': f"{1000/avg_latency:.1f}",
                    'mAP_50': f"{mAP_50:.3f}",
                    'mAP_50_95': f"{mAP_50_95:.3f}"
                })
                
                logger.info(f"RESULT [{model_name}]: Latency={avg_latency:.1f}ms, FPS={1000/avg_latency:.1f}, mAP@50={mAP_50:.3f}")
            finally:
                if os.path.exists("tmp_gt.json"): os.remove("tmp_gt.json")
                if os.path.exists("tmp_dt.json"): os.remove("tmp_dt.json")

    logger.info(f"Evaluation complete. Results saved to {results_csv}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="wisard_dataset")
    parser.add_argument("--pattern", type=str, default="yolo26n")
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    evaluate_rpi(args)
