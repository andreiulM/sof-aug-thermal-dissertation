import os
import time
import cv2
import argparse
import logging
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from jetson_pipeline.core import PipelineConfigLite
from jetson_pipeline.pipeline_lite import PipelineLite

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger("evaluate_engine")

def evaluate_engine(args):
    img_dir = os.path.join(args.dataset, "images", args.split)
    lbl_dir = os.path.join(args.dataset, "labels", args.split)
    
    if not os.path.exists(img_dir):
        logger.error(f"Image directory not found: {img_dir}")
        return
        
    img_files = [f for f in os.listdir(img_dir) if f.endswith(('.jpg', '.png'))]
    if args.limit > 0:
        img_files = img_files[:args.limit]
        
    logger.info(f"Evaluating {len(img_files)} images using Jetson Lite Pipeline...")

    config_kwargs = {
        "model_path": args.model,
        "model_device": "cuda:0",
        "esrgan_method": "dnn" if args.use_dnn else "bicubic"
    }
    
    if args.mode == "adaptive":
        config_kwargs["esrgan_auto_enhance"] = False
    elif args.mode == "adaptive_esrgan":
        config_kwargs["esrgan_auto_enhance"] = True
    elif args.mode == "force_sahi":
        config_kwargs["sahi_trigger_size_px"] = 9999
        config_kwargs["esrgan_auto_enhance"] = False

    config = PipelineConfigLite(**config_kwargs)
    
    coco_gt_dict = {"images": [], "annotations": [], "categories": [{"id": 0, "name": "Person"}]}
    coco_dt_list = []
    ann_id = 1
    total_ms = 0.0

    with PipelineLite(config) as pipeline:
        for img_id, img_name in enumerate(img_files, start=1):
            img_path = os.path.join(img_dir, img_name)
            lbl_path = os.path.join(lbl_dir, os.path.splitext(img_name)[0] + ".txt")
            
            frame = cv2.imread(img_path)
            if frame is None:
                continue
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
                                "id": ann_id,
                                "image_id": img_id,
                                "category_id": 0,
                                "bbox": [xmin_px, ymin_px, bw_px, bh_px],
                                "area": bw_px * bh_px,
                                "iscrowd": 0
                            })
                            ann_id += 1
            
            t0 = time.time()
            detections, _ = pipeline.process_frame(frame)
            latency = (time.time() - t0) * 1000.0
            
            if img_id > config.warmup_frames:
                total_ms += latency
                
            for det in detections:
                dx1, dy1, dx2, dy2 = det.bbox
                dw, dh = dx2 - dx1, dy2 - dy1
                coco_dt_list.append({
                    "image_id": img_id,
                    "category_id": det.class_id,
                    "bbox": [dx1, dy1, dw, dh],
                    "score": det.confidence
                })
                
            if img_id % 50 == 0:
                logger.info(f"Processed {img_id}/{len(img_files)}")

    avg_latency = total_ms / max(1, (len(img_files) - config.warmup_frames))
    
    import json
    with open("tmp_gt.json", "w") as f: json.dump(coco_gt_dict, f)
    with open("tmp_dt.json", "w") as f: json.dump(coco_dt_list, f)
        
    try:
        coco_gt = COCO("tmp_gt.json")
        coco_dt = coco_gt.loadRes("tmp_dt.json")
        coco_eval = COCOeval(coco_gt, coco_dt, 'bbox')
        coco_eval.evaluate()
        coco_eval.accumulate()
        coco_eval.summarize()
        
        logger.info("="*50)
        logger.info(f"  JETSON METRICS: {args.mode.upper()}")
        logger.info(f"  Average Latency : {avg_latency:.2f} ms per frame ({1000/avg_latency:.1f} FPS)")
        logger.info("="*50)
    finally:
        if os.path.exists("tmp_gt.json"): os.remove("tmp_gt.json")
        if os.path.exists("tmp_dt.json"): os.remove("tmp_dt.json")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="wisard_dataset")
    parser.add_argument("--model", type=str, default="yolo26s.engine")
    parser.add_argument("--mode", type=str, choices=["adaptive", "adaptive_esrgan", "force_sahi"], default="adaptive")
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--use_dnn", action="store_true")
    args = parser.parse_args()
    evaluate_engine(args)
