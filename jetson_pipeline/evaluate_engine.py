import argparse
import csv
import json
import logging
import os
import time
import cv2
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from jetson_pipeline.core import PipelineConfigLite
from jetson_pipeline.pipeline_lite import PipelineLite
from jetson_pipeline.stats import JetsonStatsCollector

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger("evaluate_engine")

if os.geteuid() != 0:
    print("\n[ERROR] This script must be run with sudo to access jtop stats.")
    print("Usage: sudo python3 -m jetson_pipeline.evaluate_engine ...\n")
    exit(1)


def find_eval_models(base_dir="../trained_models"):
    found_models = []
    if not os.path.exists(base_dir):
        logger.warning("Directory %s does not exist.", base_dir)
        return found_models
    for root, _, files in os.walk(base_dir):
        for filename in files:
            if "swinir" in filename.lower():
                continue
            if filename.endswith((".engine", ".pt")):
                if "best" in filename or filename.endswith(".engine"):
                    found_models.append(os.path.join(root, filename))
    return sorted(found_models)


def evaluate_single_engine(eval_args, model_path):
    img_dir = os.path.join(eval_args.dataset, "images", eval_args.split)
    lbl_dir = os.path.join(eval_args.dataset, "labels", eval_args.split)
    if not os.path.exists(img_dir):
        logger.error("Image directory not found: %s", img_dir)
        return None
    img_files = [f for f in os.listdir(img_dir) if f.endswith((".jpg", ".png"))]
    if eval_args.limit > 0:
        img_files = img_files[: eval_args.limit]
    logger.info("--- Evaluating Model: %s ---", os.path.basename(model_path))
    config_kwargs = {
        "model_path": model_path,
        "model_device": "cuda:0",
        # Map --enhancer to sr_method so EnhancerLite picks the right backend
        "sr_method": eval_args.enhancer,
    }
    if eval_args.mode == "adaptive":
        config_kwargs["sr_auto_enhance"] = False
    elif eval_args.mode == "adaptive_sr":
        config_kwargs["sr_auto_enhance"] = True
    elif eval_args.mode == "force_sahi":
        config_kwargs["sahi_trigger_size_px"] = 9999
        config_kwargs["sr_auto_enhance"] = False
    config = PipelineConfigLite(**config_kwargs)
    coco_gt_dict = {
        "images": [],
        "annotations": [],
        "categories": [{"id": 0, "name": "Person"}],
    }
    coco_dt_list = []
    ann_id = 1
    total_ms = 0.0
    processed_count = 0
    is_rtdetr = "rtdetr" in os.path.basename(model_path).lower()
    stats_collector = JetsonStatsCollector(
        interval=0.2
    )  # High frequency for better accuracy

    with PipelineLite(config) as pipeline, stats_collector:
        for img_id, img_name in enumerate(img_files, start=1):
            img_path = os.path.join(img_dir, img_name)
            lbl_path = os.path.join(lbl_dir, os.path.splitext(img_name)[0] + ".txt")
            frame = cv2.imread(img_path)
            if frame is None:
                continue
            h, w = frame.shape[:2]
            coco_gt_dict["images"].append(
                {
                    "id": int(img_id),
                    "file_name": img_name,
                    "width": int(w),
                    "height": int(h),
                }
            )
            if os.path.exists(lbl_path):
                with open(lbl_path, "r", encoding="utf-8") as f_lbl:
                    for line in f_lbl:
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
                                    "bbox": [
                                        float(xmin_px),
                                        float(ymin_px),
                                        float(bw_px),
                                        float(bh_px),
                                    ],
                                    "area": float(bw_px * bh_px),
                                    "iscrowd": 0,
                                }
                            )
                            ann_id += 1
            t0 = time.time()
            if eval_args.engine_only:
                detections = pipeline.slicer.detect_standard(frame)
            else:
                detections, _ = pipeline.process_frame(frame)
            latency = (time.time() - t0) * 1000.0
            if img_id > config.warmup_frames:
                total_ms += latency
                processed_count += 1
            for det in detections:
                dx1, dy1, dx2, dy2 = det.bbox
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
                logger.info("Processed %d/%d", img_id, len(img_files))
    avg_latency = total_ms / max(1, processed_count)
    power_stats = stats_collector.get_averages()

    gt_json = f"tmp_gt_{os.path.basename(model_path)}.json"
    dt_json = f"tmp_dt_{os.path.basename(model_path)}.json"
    with open(gt_json, "w", encoding="utf-8") as f_gt:
        json.dump(coco_gt_dict, f_gt)
    with open(dt_json, "w", encoding="utf-8") as f_dt:
        json.dump(coco_dt_list, f_dt)
    try:
        if not coco_dt_list:
            logger.warning(
                "No detections for %s. Skipping metrics.", os.path.basename(model_path)
            )
            return {
                "model_name": os.path.basename(model_path),
                "avg_latency_ms": f"{avg_latency:.2f}",
                "fps": f"{1000 / avg_latency:.1f}",
                "mAP_50": "0.000",
                "mAP_50_95": "0.000",
                "recall": "0.000",
                "recall50": "0.000",
                **{
                    k: (f"{v:.2f}" if isinstance(v, (int, float)) else str(v))
                    for k, v in power_stats.items()
                },
            }
        coco_gt = COCO(gt_json)
        coco_dt = coco_gt.loadRes(dt_json)
        coco_eval = COCOeval(coco_gt, coco_dt, "bbox")
        coco_eval.evaluate()
        coco_eval.accumulate()
        coco_eval.summarize()
        
        try:
            recall50 = coco_eval.eval['recall'][0, 0, 0, 2]
            if recall50 == -1:
                recall50 = 0.0
        except Exception as e:
            raise RuntimeError("Failed to extract Recall@0.50 from COCO metrics.") from e
            
        return {
            "model_name": os.path.basename(model_path),
            "avg_latency_ms": f"{avg_latency:.2f}",
            "fps": f"{1000 / avg_latency:.1f}",
            "mAP_50": f"{coco_eval.stats[1]:.3f}",
            "mAP_50_95": f"{coco_eval.stats[0]:.3f}",
            "recall": f"{coco_eval.stats[8]:.3f}",
            "recall50": f"{recall50:.3f}",
            **{
                k: (f"{v:.2f}" if isinstance(v, (int, float)) else str(v))
                for k, v in power_stats.items()
            },
        }
    except Exception as e:
        logger.error("Evaluation failed for %s: %s", model_path, e)
        raise RuntimeError(f"Hard failure: Metric calculation failed for {model_path}") from e
    finally:
        for tmp in [gt_json, dt_json]:
            if os.path.exists(tmp):
                os.remove(tmp)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="wisard_dataset")
    parser.add_argument("--models_dir", type=str, default="../trained_models")
    parser.add_argument(
        "--mode",
        type=str,
        choices=["adaptive", "adaptive_sr", "force_sahi"],
        default="adaptive",
    )
    parser.add_argument(
        "--enhancer",
        type=str,
        choices=["swinir", "dnn", "bicubic"],
        default="bicubic",
        help=(
            "SR backend used when mode=adaptive_sr triggers enhancement. "
            "swinir: SwinIR-Light x2 (neural, needs swinir_realsr_x2.pth). "
            "dnn: OpenCV ESPCN (needs ESPCN_x2.pb). "
            "bicubic: OpenCV INTER_CUBIC fallback."
        ),
    )
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--use_dnn", action="store_true",
                        help="Deprecated: use --enhancer dnn instead")
    parser.add_argument(
        "--engine_only",
        action="store_true",
        help="Evaluate standalone model without pipeline logic",
    )
    args = parser.parse_args()
    engine_models = find_eval_models(args.models_dir)
    if not engine_models:
        logger.error("No .engine models found in %s", args.models_dir)
        exit(1)
    logger.info("Found %d models to evaluate.", len(engine_models))
    TIMESTAMP = time.strftime("%Y%m%d_%H%M%S")
    RESULTS_CSV = f"jetson_evaluation_{TIMESTAMP}.csv"
    all_results = []
    for m_path in engine_models:
        res = evaluate_single_engine(args, m_path)
        if res:
            all_results.append(res)
    if all_results:
        # Collect all unique keys for CSV header
        fieldnames = set()
        for res in all_results:
            fieldnames.update(res.keys())

        # Sort keys to keep them consistent (optional, but good for readability)
        sorted_fields = sorted(list(fieldnames))

        with open(RESULTS_CSV, "w", newline="", encoding="utf-8") as f_res:
            writer = csv.DictWriter(f_res, fieldnames=sorted_fields)
            writer.writeheader()
            writer.writerows(all_results)
        logger.info("Full evaluation complete. Results saved to %s", RESULTS_CSV)
