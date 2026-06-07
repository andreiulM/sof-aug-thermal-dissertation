"""
Targeted Desktop Pipeline Benchmark — Top 3 Models Only
========================================================
Evaluates the top 3 performing engines through the full Thermal SAR Pipeline
on the RTX 5070 desktop, using evaluate_pipeline.py (pycocotools-based).

Top 3 models selected based on raw engine benchmarks (desktop + Jetson):
  1. rtdetr_l_thermal_sar2  — Best transformer (60.5% mAP50 FP16)
  2. yolo26s_thermal_sar_3datasets2 — Best CNN-Small (54.0% mAP50 INT8)
  3. yolo26n_thermal_sar2   — Best CNN-Nano 640px (41.7% mAP50 INT8)

For RT-DETR and YOLO-S, this script uses the dynamic engines from
desktop_engines/rtdetr_fp16/dynamic/ and desktop_engines/dynamic/ respectively,
which support variable input shapes required by SAHI slice processing.
For YOLO-Nano, it uses the .pt weights since no dynamic engine was exported.
"""

import os
import sys
import time
import logging
import argparse
import pandas as pd

from evaluate_pipeline import evaluate as run_pipeline_eval

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger("top_desktop_pipelines")

DATASET_PATH = "wisard_dataset"
SPLIT = "test"

# Top 3 models — use dynamic engines where available, .pt fallback otherwise
TOP_MODELS = [
    # {
    #     "name": "rtdetr_l_thermal_sar2",
    #     "path": "desktop_engines/dynamic_batch9/rtdetr_l_thermal_sar2.engine",
    #     "fallback_pt": "runs/detect/rtdetr_l_thermal_sar2/weights/best.pt",
    # },
    # {
    #     "name": "yolo26s_thermal_sar_3datasets2",
    #     "path": "desktop_engines/dynamic_batch9/yolo26s_thermal_sar_3datasets2.engine",
    #     "fallback_pt": "runs/detect/yolo26s_thermal_sar_3datasets2/weights/best.pt",
    # },
    # {
    #     "name": "yolo26n_thermal_sar2",
    #     "path": "desktop_engines/dynamic_batch9/yolo26n_thermal_sar2.engine",
    #     "fallback_pt": "runs/detect/yolo26n_thermal_sar2/weights/best.pt",
    # },
    {
        "name": "rtdetr_l_thermal_sar_3datasets_final_tuning",
        "path": "desktop_engines/rtdetr_fp16/dynamic/rtdetr_l_thermal_sar_3datasets_final_tuning.engine",
    }
]

# Pipeline configurations to benchmark (same set as run_all_benchmarks.py)
PIPELINE_CONFIGS = [
    {"mode": "adaptive", "enhancer": "clahe", "label": "adaptive_none"},
    {"mode": "force_sahi", "enhancer": "clahe", "label": "force_sahi_none"},
    {"mode": "adaptive_sr", "enhancer": "clahe", "label": "adaptive_sr_clahe"},
    {
        "mode": "adaptive_sr",
        "enhancer": "realesrgan",
        "label": "adaptive_sr_realesrgan",
    },
    {"mode": "adaptive_sr", "enhancer": "swinir", "label": "adaptive_sr_swinir"},
]


def resolve_model_path(model_info: dict) -> str:
    """Return the dynamic engine path or raise an error if not found."""
    if os.path.exists(model_info["path"]):
        logger.info(f"Using DYNAMIC engine: {model_info['path']}")
        return model_info["path"]
    else:
        raise FileNotFoundError(
            f"CRITICAL ERROR: Dynamic engine not found for {model_info['name']} at {model_info['path']}. "
            f"Refusing to fall back to unoptimized PyTorch weights."
        )


def run_targeted_benchmark(limit: int, slicer: str):
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    all_results = []

    logger.info("=" * 60)
    logger.info("DESKTOP TOP-3 PIPELINE BENCHMARK")
    logger.info(f"Models: {[m['name'] for m in TOP_MODELS]}")
    logger.info(f"Configs: {[c['label'] for c in PIPELINE_CONFIGS]}")
    logger.info(f"Limit: {limit if limit > 0 else 'All images'}")
    logger.info("=" * 60)

    for model_info in TOP_MODELS:
        model_name = model_info["name"]

        try:
            model_path = resolve_model_path(model_info)
        except FileNotFoundError as e:
            logger.error(str(e))
            continue

        for config in PIPELINE_CONFIGS:
            mode = config["mode"]
            enhancer = config["enhancer"]
            label = config["label"]

            logger.info(f"\n{'=' * 60}")
            logger.info(f"MODEL: {model_name} | CONFIG: {label}")
            logger.info(f"{'=' * 60}")

            try:
                # Phase A: Standard (raw model, no pipeline)
                logger.info("[Phase A] Standard Model Validation...")
                model_metrics = run_pipeline_eval(
                    dataset_path=DATASET_PATH,
                    model_path=model_path,
                    mode="standard",
                    limit=limit,
                    split=SPLIT,
                    slicer=slicer,
                )

                # Phase B: Pipeline mode
                logger.info(f"[Phase B] Pipeline: {mode} with {enhancer}...")
                pipeline_metrics = run_pipeline_eval(
                    model_path=model_path,
                    dataset_path=DATASET_PATH,
                    split=SPLIT,
                    mode=mode,
                    enhancer=enhancer,
                    limit=limit,
                    slicer=slicer,
                )

                if model_metrics and pipeline_metrics:
                    all_results.append(
                        {
                            "Model": model_name,
                            "Engine": os.path.basename(model_path),
                            "Dataset": "master_thermal",
                            "Pipeline Mode": mode,
                            "Enhancer Type": enhancer
                            if mode == "adaptive_sr"
                            else "none",
                            "Model Recall (AR)": f"{model_metrics.get('recall', 0):.3f}",
                            "Model Recall@0.50": f"{model_metrics.get('recall50', 0):.3f}",
                            "Model mAP@0.50": f"{model_metrics.get('map50', 0):.3f}",
                            "Model AP_small": f"{model_metrics.get('ap_small', 0):.3f}",
                            "Model AR_small": f"{model_metrics.get('ar_small', 0):.3f}",
                            "Pipeline Recall (AR)": f"{pipeline_metrics.get('recall', 0):.3f}",
                            "Pipeline Recall@0.50": f"{pipeline_metrics.get('recall50', 0):.3f}",
                            "Pipeline mAP@0.50": f"{pipeline_metrics.get('map50', 0):.3f}",
                            "Pipeline AP_small": f"{pipeline_metrics.get('ap_small', 0):.3f}",
                            "Pipeline AR_small": f"{pipeline_metrics.get('ar_small', 0):.3f}",
                            "Pipeline Latency (ms)": f"{pipeline_metrics.get('avg_latency', 0):.2f}",
                            "Pipeline Boost (Recall AR)": f"{(pipeline_metrics.get('recall', 0) - model_metrics.get('recall', 0)):.3f}",
                            "Pipeline Boost (Recall@0.50)": f"{(pipeline_metrics.get('recall50', 0) - model_metrics.get('recall50', 0)):.3f}",
                            "Pipeline Boost (mAP@0.50)": f"{(pipeline_metrics.get('map50', 0) - model_metrics.get('map50', 0)):.3f}",
                            "Pipeline Boost (AP_small)": f"{(pipeline_metrics.get('ap_small', 0) - model_metrics.get('ap_small', 0)):.3f}",
                        }
                    )
                    logger.info(
                        f"RESULT: {model_name} [{label}] — "
                        f"Pipeline mAP50={pipeline_metrics.get('map50', 0):.3f}, "
                        f"Pipeline AR={pipeline_metrics.get('recall', 0):.3f}, "
                        f"Latency={pipeline_metrics.get('avg_latency', 0):.1f}ms"
                    )

            except Exception as e:
                logger.error(f"Failed: {model_name} [{label}]: {e}")
                import traceback

                logger.error(traceback.format_exc())

    if all_results:
        df = pd.DataFrame(all_results)
        df = df.sort_values(by="Pipeline Recall (AR)", ascending=False)

        output_csv = os.path.join(
            "desktop_final_benchmark",
            f"rt_detr_3datasets_pipeline_benchmark_{timestamp}.csv",
        )
        os.makedirs("desktop_final_benchmark", exist_ok=True)
        df.to_csv(output_csv, index=False)

        logger.info(f"\n{'#' * 60}")
        logger.info("TOP-3 DESKTOP PIPELINE BENCHMARK COMPLETE")
        logger.info(f"{'#' * 60}")
        logger.info(f"\n{df.to_string(index=False)}")
        logger.info(f"\nResults saved to: {output_csv}")
    else:
        logger.warning("No results collected. Check errors above.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Benchmark top 3 desktop models through the full Thermal SAR Pipeline."
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Limit images per evaluation (0 for all, e.g. 50 for quick test).",
    )
    parser.add_argument(
        "--slicer",
        type=str,
        default="sahi",
        choices=["sahi", "microslicer"],
        help="Slicer backend to use (sahi or microslicer).",
    )
    args = parser.parse_args()

    logging.getLogger("ultralytics").setLevel(logging.ERROR)
    run_targeted_benchmark(limit=args.limit, slicer=args.slicer)
