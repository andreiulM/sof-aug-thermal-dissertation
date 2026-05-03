import os
import json
import logging
from ultralytics import YOLO

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def evaluate_model(model_path: str, data_yaml: str, imgsz: int = 640):
    """
    Evaluates a trained model and extracts precision, recall, and mAP metrics.
    Compatible with YOLO and RT-DETR via the Ultralytics API.
    """
    logger.info(f"Loading model from {model_path}...")
    # Ultralytics YOLO class can also load RT-DETR models
    from ultralytics import YOLO
    model = YOLO(model_path)

    logger.info(f"Validating model on {data_yaml} at image size {imgsz}...")
    results = model.val(
        data=data_yaml,
        imgsz=imgsz,
        split="test",
        save_json=True,
        half=True,
        conf=0.20,
        iou=0.45,
        device="0",
    )

    logger.info("======= BASE METRICS =======")
    logger.info(f"Recall (Overall):      {results.results_dict['metrics/recall(B)']:.4f}")
    logger.info(f"Precision (Overall):   {results.results_dict['metrics/precision(B)']:.4f}")
    logger.info(f"mAP@50:                {results.results_dict['metrics/mAP50(B)']:.4f}")
    logger.info(f"mAP@50-95:             {results.results_dict['metrics/mAP50-95(B)']:.4f}")

    return results


if __name__ == "__main__":
    MODEL_WEIGHTS = "runs/detect/yolo26s_hit_uav_person2/weights/best.pt"
    DATA_YAML = "training_yaml_files/hit_uav.yaml"

    evaluate_model(MODEL_WEIGHTS, DATA_YAML, imgsz=640)
