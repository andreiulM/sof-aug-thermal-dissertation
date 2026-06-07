import os
import json
import logging
import queue
import threading
import time
import argparse
import cv2
import numpy as np

from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from desktop_thermal_sar_pipeline.config import PipelineConfig
from desktop_thermal_sar_pipeline.pipeline import ThermalSARPipeline

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger("evaluate_pipeline")


def parse_yolo_labels(lbl_path, img_w, img_h):
    bboxes = []
    if not os.path.exists(lbl_path):
        return bboxes

    with open(lbl_path, "r") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 5:
                # YOLO format: class, x_center, y_center, width, height (normalized)
                x_c = float(parts[1]) * img_w
                y_c = float(parts[2]) * img_h
                w = float(parts[3]) * img_w
                h = float(parts[4]) * img_h

                x_min = x_c - w / 2.0
                y_min = y_c - h / 2.0

                bboxes.append([x_min, y_min, w, h])
    return bboxes


class _PrefetchLoader:
    """
    Prefetches images and labels on a background thread so that
    cv2.imread + label parsing never blocks the GPU inference thread.
    Sentinel value ``None`` marks end-of-stream in the queue.
    """

    _SENTINEL = None

    def __init__(self, img_files, img_dir, lbl_dir, prefetch: int = 8):
        self._img_files = img_files
        self._img_dir = img_dir
        self._lbl_dir = lbl_dir
        self._queue: queue.Queue = queue.Queue(maxsize=prefetch)
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    def _worker(self) -> None:
        for img_name in self._img_files:
            img_path = os.path.join(self._img_dir, img_name)
            lbl_path = os.path.join(self._lbl_dir, os.path.splitext(img_name)[0] + ".txt")
            frame = cv2.imread(img_path)
            self._queue.put((img_name, frame, lbl_path))
        # Signal end-of-stream
        self._queue.put(self._SENTINEL)

    def __iter__(self):
        while True:
            item = self._queue.get()
            if item is self._SENTINEL:
                return
            yield item


def evaluate(
    dataset_path: str,
    model_path: str,
    mode: str = "adaptive",
    limit: int = 0,
    split: str = "test",
    enhancer: str = "realesrgan",
    slicer: str = "sahi",
):
    """
    Evaluates the Thermal SAR Pipeline over a dataset.
    modes:
      - "adaptive": SAHI dynamically triggers if objects are too small (Your exact thesis pipeline).
      - "adaptive_sr": SAHI + ESRGAN dynamically trigger based on object size (Fully loaded thesis pipeline).
      - "force_sahi": SAHI runs on every single frame statically.
    """
    img_dir = os.path.join(dataset_path, "images", split)
    lbl_dir = os.path.join(dataset_path, "labels", split)

    if not os.path.exists(img_dir):
        # Fallback to val if test doesn't exist
        if split == "test" and os.path.exists(
            os.path.join(dataset_path, "images", "val")
        ):
            logger.info("Split 'test' not found. Falling back to 'val' split.")
            split = "val"
            img_dir = os.path.join(dataset_path, "images", split)
            lbl_dir = os.path.join(dataset_path, "labels", split)
        else:
            logger.error(f"Image directory not found: {img_dir}")
            return

    img_files = sorted(f for f in os.listdir(img_dir) if f.endswith((".jpg", ".png")))
    if limit > 0:
        img_files = img_files[:limit]

    logger.info(f"Found {len(img_files)} images for evaluation.")

    config_kwargs = {
        "model_path": model_path,
        "half_precision": True,
        "target_class_ids": (0,),
        "enhancer_type": enhancer,
        # Disable runtime autonomy features during evaluation so metrics are clean.
        # Ghost tracking inserts false positives; survey scans add inconsistency.
        "autonomy_enabled": False,
        "tracking_enabled": False,
        "slicer_backend": slicer,
    }

    if mode == "standard":
        config_kwargs["sahi_enabled"] = False
        config_kwargs["sr_auto_enhance"] = False
        logger.info("Evaluating STANDARD (No SAHI, No SR)")
    elif mode == "adaptive":
        config_kwargs["sr_auto_enhance"] = False
        logger.info(
            "Evaluating ADAPTIVE SAHI (Pipeline dynamically chooses Standard vs SAHI based on bbox size)"
        )
    elif mode == "adaptive_sr":
        config_kwargs["sr_auto_enhance"] = True
        logger.info(
            f"Evaluating FULL HYBRID ADAPTIVE (Standard -> SAHI -> {enhancer.upper()} escalating based on bbox size)"
        )
    elif mode == "force_sahi":
        config_kwargs["sahi_trigger_size_px"] = 9999
        config_kwargs["sr_auto_enhance"] = False
        logger.info("Evaluating FORCED SAHI (SAHI runs on 100% of frames)")

    config = PipelineConfig(**config_kwargs)

    coco_gt_dict = {
        "images": [],
        "annotations": [],
        "categories": [{"id": 0, "name": "Person"}],
    }

    coco_dt_list = []
    annotation_id = 1
    total_latency_ms = 0.0

    resolved_enhancer_path = None
    loader = _PrefetchLoader(img_files, img_dir, lbl_dir, prefetch=8)
    with ThermalSARPipeline(config) as pipeline:
        logger.info("Pipeline Initialized. Starting Inference (prefetch loader active)...")

        for img_id, (img_name, frame, lbl_path) in enumerate(loader, start=1):
            if frame is None:
                continue

            img_h, img_w = frame.shape[:2]

            # Ground truth image record
            coco_gt_dict["images"].append(
                {"id": img_id, "file_name": img_name, "width": img_w, "height": img_h}
            )

            # Ground truth annotations record
            gt_boxes = parse_yolo_labels(lbl_path, img_w, img_h)
            for box in gt_boxes:
                coco_gt_dict["annotations"].append(
                    {
                        "id": annotation_id,
                        "image_id": img_id,
                        "category_id": 0,
                        "bbox": box,
                        "area": box[2] * box[3],
                        "iscrowd": 0,
                    }
                )
                annotation_id += 1

            # INFERENCE
            t0 = time.perf_counter()
            result = pipeline.process_frame(frame)
            latency_ms = (time.perf_counter() - t0) * 1000.0

            if img_id > config.warmup_frames:
                total_latency_ms += latency_ms

            # Predictions record
            for det in result.detections:
                x1, y1, x2, y2 = det.bbox
                w, h = x2 - x1, y2 - y1
                if det.class_id == 0:
                    coco_dt_list.append(
                        {
                            "image_id": img_id,
                            "category_id": 0,
                            "bbox": [x1, y1, w, h],
                            "score": det.confidence,
                        }
                    )

            if img_id % 100 == 0:
                logger.info(
                    f"Processed {img_id}/{len(img_files)} frames... Current pipeline mode: {result.mode}"
                )
        resolved_enhancer_path = pipeline._enhancer.resolved_path

    avg_latency = total_latency_ms / max(1, (len(img_files) - config.warmup_frames))

    logger.info("Inference complete. Calculating COCO metrics...")

    # Write temporary JSONs for pycocotools
    gt_json_path = f"tmp_gt_{mode}.json"
    dt_json_path = f"tmp_dt_{mode}.json"

    with open(gt_json_path, "w") as f:
        json.dump(coco_gt_dict, f)
    with open(dt_json_path, "w") as f:
        json.dump(coco_dt_list, f)
    try:
        if not coco_dt_list:
            logger.warning(
                "No detections were made across the tested frames. Evaluation metrics cannot be computed."
            )
            return {
                "mode": mode,
                "avg_latency": avg_latency,
                "map": 0.0,
                "map50": 0.0,
                "ap_small": 0.0,
                "recall": 0.0,
                "recall50": 0.0,
                "ar_small": 0.0,
                "resolved_enhancer_path": resolved_enhancer_path,
            }

        coco_gt = COCO(gt_json_path)
        coco_dt = coco_gt.loadRes(dt_json_path)

        coco_eval = COCOeval(coco_gt, coco_dt, "bbox")
        coco_eval.evaluate()
        coco_eval.accumulate()
        coco_eval.summarize()

        logger.info("=" * 50)
        logger.info(f"  FINAL PIPELINE METRICS: {mode.upper()}")
        logger.info("=" * 50)
        fps = 1000 / avg_latency if avg_latency > 0 else 0.0
        logger.info(
            f"  Average Pipeline Latency : {avg_latency:.2f} ms per frame ({fps:.1f} FPS)"
        )
        logger.info("=" * 50)

        try:
            recall50 = coco_eval.eval['recall'][0, 0, 0, 2]
            if recall50 == -1:
                recall50 = 0.0
        except Exception as e:
            raise RuntimeError("Failed to extract Recall@0.50 from COCO metrics.") from e

        return {
            "mode": mode,
            "avg_latency": avg_latency,
            "map": coco_eval.stats[0] if len(coco_eval.stats) > 0 else 0,
            "map50": coco_eval.stats[1] if len(coco_eval.stats) > 1 else 0,
            "ap_small": coco_eval.stats[3] if len(coco_eval.stats) > 3 else 0,
            "recall": coco_eval.stats[8] if len(coco_eval.stats) > 8 else 0,  # AR@100
            "recall50": recall50,
            "ar_small": coco_eval.stats[9] if len(coco_eval.stats) > 9 else 0,
            "resolved_enhancer_path": resolved_enhancer_path,
        }

    except Exception as e:
        import traceback
        logger.error(f"Failed to calculate COCO eval metrics: {e}")
        logger.error(traceback.format_exc())
        raise RuntimeError(f"Hard failure: Metric calculation failed for {mode}") from e

    finally:
        if os.path.exists(gt_json_path):
            os.remove(gt_json_path)
        if os.path.exists(dt_json_path):
            os.remove(dt_json_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset", type=str, default="wisard_dataset", help="Path to dataset root"
    )
    parser.add_argument(
        "--model",
        type=str,
        default="runs/detect/rtdetr_l_thermal_sar/weights/best.pt",
        help="Path to best.pt weights",
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=["standard", "adaptive", "adaptive_sr", "force_sahi"],
        default="adaptive",
    )
    parser.add_argument(
        "--limit", type=int, default=0, help="Limit number of images for quick testing"
    )
    parser.add_argument(
        "--split",
        type=str,
        default="test",
        help="Which dataset split to evaluate on (test, val)",
    )

    parser.add_argument(
        "--enhancer",
        type=str,
        choices=["realesrgan", "swinir", "clahe"],
        default="realesrgan",
        help="Which enhancer model to use",
    )
    parser.add_argument(
        "--slicer",
        type=str,
        choices=["sahi", "microslicer"],
        default="sahi",
        help="Which slicer backend to use (sahi or microslicer)",
    )

    args = parser.parse_args()
    evaluate(
        dataset_path=args.dataset,
        model_path=args.model,
        mode=args.mode,
        limit=args.limit,
        split=args.split,
        enhancer=args.enhancer,
        slicer=args.slicer,
    )
