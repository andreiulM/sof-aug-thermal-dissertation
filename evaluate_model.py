import os
import json
import logging
from ultralytics import YOLO

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def evaluate_yolo(model_path: str, data_yaml: str, imgsz: int = 640):
    """
    Evaluates a trained YOLO model and extracts precision, recall, and mAP metrics.
    By setting 'save_json=True', pycocotools will calculate detailed COCO metrics 
    including AP_small (Average Precision for small objects) and AR_small (Average Recall for small objects).
    """
    logger.info(f"Loading model from {model_path}...")
    model = YOLO(model_path)
    
    logger.info(f"Validating model on {data_yaml} at image size {imgsz}...")
    # NOTE: save_json=True is necessary to get pycocotools COCO evaluation (AP_small, AR_small, etc.)
    results = model.val(
        data=data_yaml,
        imgsz=imgsz,
        split='test',      # Use 'test' if you have a test split in your yaml, otherwise 'val'
        save_json=True,    # Crucial for deep COCO metrics (AP_S, AR_S)
        half=True,         # Use FP16 if you want to test the accuracy you'd get on embedded devices
        conf=0.20,         # Minimum confidence to consider
        iou=0.45,          # NMS IoU threshold
        device='0'         # Evaluate on GPU 0
    )
    
    # 1. Base Ultralytics Metrics
    logger.info("======= BASE METRICS =======")
    logger.info(f"Recall (Overall):      {results.results_dict['metrics/recall(B)']:.4f}")
    logger.info(f"Precision (Overall):   {results.results_dict['metrics/precision(B)']:.4f}")
    logger.info(f"mAP@50:                {results.results_dict['metrics/mAP50(B)']:.4f}")
    logger.info(f"mAP@50-95:             {results.results_dict['metrics/mAP50-95(B)']:.4f}")
    
    # 2. Timing / Latency Metrics
    logger.info("======= LATENCY METRICS (ms/frame) =======")
    speed = results.speed
    total_time_ms = speed['preprocess'] + speed['inference'] + speed['postprocess']
    logger.info(f"Preprocess:            {speed['preprocess']:.2f} ms")
    logger.info(f"Inference:             {speed['inference']:.2f} ms")
    logger.info(f"Postprocess/NMS:       {speed['postprocess']:.2f} ms")
    logger.info(f"Total Framework Latency: {total_time_ms:.2f} ms ({1000/total_time_ms:.1f} FPS)")

if __name__ == "__main__":
    MODEL_WEIGHTS = "runs/detect/yolo26s_hit_uav_person2/weights/best.pt"
    DATA_YAML = "wisard.yaml"
    
    evaluate_yolo(MODEL_WEIGHTS, DATA_YAML, imgsz=640)
