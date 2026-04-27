import argparse
import csv
import json
import logging
import os
import time
import cv2
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from rpi_pipeline.config import PipelineConfigRPi
from rpi_pipeline.pipeline import RPiThermalPipeline

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger("evaluate_rpi")


def find_ncnn_models(base_dir="runs/detect", pattern="yolo26n"):
    ncnn_models = []
    if not os.path.exists(base_dir):
        logger.warning(
            "Directory %s does not exist. Scanning 'runs' instead.", base_dir
        )
        base_dir = "runs"

    for root, dirs, _ in os.walk(base_dir):
        for d in dirs:
            if d.endswith("_ncnn_model"):
                full_path = os.path.join(root, d)
                if pattern in full_path:
                    ncnn_models.append(full_path)
    return ncnn_models


def evaluate_rpi(eval_config):
    img_dir = os.path.join(eval_config.dataset, "images", eval_config.split)
    lbl_dir = os.path.join(eval_config.dataset, "labels", eval_config.split)

    if not os.path.exists(img_dir):
        logger.error("Image directory not found: %s", img_dir)
        return

    models = find_ncnn_models(
        base_dir=eval_config.runs_dir, pattern=eval_config.pattern
    )
    if not models:
        logger.warning(
            "No NCNN models found matching '%s' in %s",
            eval_config.pattern,
            eval_config.runs_dir,
        )
        return

    logger.info("Found %d models to evaluate: %s", len(models), models)

    img_files = [f for f in os.listdir(img_dir) if f.endswith((".jpg", ".png"))]
    if eval_config.limit > 0:
        img_files = img_files[: eval_config.limit]

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    results_csv = f"rpi_evaluation_{timestamp}.csv"
    with open(results_csv, mode="w", newline="", encoding="utf-8") as csvfile:
        fieldnames = ["model_name", "avg_latency_ms", "fps", "map_50", "map_50_95", "recall"]
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()

        for model_path in models:
            model_name = os.path.basename(model_path)
            logger.info("--- Evaluating Model: %s ---", model_name)
            is_rtdetr = "rtdetr" in model_name.lower()
            config = PipelineConfigRPi(model_path=model_path, model_device="cpu")

            coco_gt_dict = {
                "images": [],
                "annotations": [],
                "categories": [{"id": 0, "name": "Person"}],
            }
            coco_dt_list = []
            ann_id = 1
            total_ms = 0.0
            processed_count = 0

            with RPiThermalPipeline(config) as pipeline:
                for img_id, img_name in enumerate(img_files, start=1):
                    img_path = os.path.join(img_dir, img_name)
                    lbl_path = os.path.join(
                        lbl_dir, os.path.splitext(img_name)[0] + ".txt"
                    )
                    frame = cv2.imread(img_path)
                    if frame is None:
                        continue
                    h, w = frame.shape[:2]
                    coco_gt_dict["images"].append(
                        {"id": int(img_id), "file_name": img_name, "width": int(w), "height": int(h)}
                    )
                    if os.path.exists(lbl_path):
                        with open(lbl_path, "r", encoding="utf-8") as f:
                            for line in f:
                                parts = line.strip().split()
                                if len(parts) >= 5:
                                    xc, yc, bw, bh = [float(x) for x in parts[1:5]]
                                    bw_px, bh_px = bw * w, bh * h
                                    xmin_px = (xc * w) - (bw_px / 2.0)
                                    ymin_px = (yc * h) - (bh_px / 2.0)
                                    coco_gt_dict["annotations"].append(
                                        {
                                            "id": int(ann_id),
                                            "image_id": int(img_id),
                                            "category_id": 0,
                                            "bbox": [float(xmin_px), float(ymin_px), float(bw_px), float(bh_px)],
                                            "area": float(bw_px * bh_px),
                                            "iscrowd": 0,
                                        }
                                    )
                                    ann_id += 1
                    t0 = time.time()
                    res = pipeline.process_frame(frame)
                    latency = (time.time() - t0) * 1000.0
                    if img_id > config.warmup_frames:
                        total_ms += latency
                        processed_count += 1
                    for det in res.detections:
                        dx1, dy1, dx2, dy2 = [float(x) for x in det.bbox]
                        dw, dh = dx2 - dx1, dy2 - dy1
                        cls_id = int(det.class_id)
                        if is_rtdetr and cls_id != 0:
                            cls_id = 0
                        coco_dt_list.append(
                            {
                                "image_id": int(img_id),
                                "category_id": cls_id,
                                "bbox": [float(dx1), float(dy1), float(dw), float(dh)],
                                "score": float(det.confidence),
                            }
                        )
                    if img_id % 50 == 0:
                        logger.info("[%s] Processed %d/%d", model_name, img_id, len(img_files))

            avg_latency = total_ms / max(1, processed_count)
            with open("tmp_gt.json", "w", encoding="utf-8") as f:
                json.dump(coco_gt_dict, f)
            with open("tmp_dt.json", "w", encoding="utf-8") as f:
                json.dump(coco_dt_list, f)

            try:
                if not coco_dt_list:
                    logger.warning("[%s] No detections made. Skipping metrics.", model_name)
                    writer.writerow(
                        {
                            "model_name": model_name,
                            "avg_latency_ms": f"{avg_latency:.2f}",
                            "fps": f"{1000 / avg_latency:.1f}",
                            "map_50": "0.000",
                            "map_50_95": "0.000",
                            "recall": "0.000",
                        }
                    )
                    continue

                coco_gt = COCO("tmp_gt.json")
                coco_dt = coco_gt.loadRes("tmp_dt.json")
                coco_eval = COCOeval(coco_gt, coco_dt, "bbox")
                coco_eval.evaluate()
                coco_eval.accumulate()
                coco_eval.summarize()

                writer.writerow(
                    {
                        "model_name": model_name,
                        "avg_latency_ms": f"{avg_latency:.2f}",
                        "fps": f"{1000 / avg_latency:.1f}",
                        "map_50": f"{coco_eval.stats[1]:.3f}",
                        "map_50_95": f"{coco_eval.stats[0]:.3f}",
                        "recall": f"{coco_eval.stats[8]:.3f}",
                    }
                )

                logger.info(
                    "RESULT [%s]: Latency=%.1fms, FPS=%.1f, mAP@50=%.3f",
                    model_name,
                    avg_latency,
                    1000 / avg_latency,
                    map_50,
                )
            finally:
                for tmp_file in ["tmp_gt.json", "tmp_dt.json"]:
                    if os.path.exists(tmp_file):
                        os.remove(tmp_file)

    logger.info("Evaluation complete. Results saved to %s", results_csv)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="wisard_dataset")
    parser.add_argument("--runs_dir", type=str, default="runs/detect")
    parser.add_argument("--pattern", type=str, default="yolo26n")
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    evaluate_rpi(args)
