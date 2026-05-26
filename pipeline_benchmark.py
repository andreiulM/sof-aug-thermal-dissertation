import os
import glob
import time
import pandas as pd
import logging
import argparse
from evaluate_pipeline import evaluate as run_pipeline_eval

# Dataset path is fixed to the physical directory, but labeled as "master_thermal" in the output CSV
DATASET_PATH = "wisard_dataset"
MODEL_RUNS_DIR = "runs/detect"
DEVICE = "0"
SPLIT = "test"

def run_comprehensive_benchmark(pipeline_mode: str, enhancer_type: str, max_images: int):
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    
    # Clean name for files
    enh_label = enhancer_type if pipeline_mode == "adaptive_sr" else "none"
    os.makedirs("logs", exist_ok=True)
    log_file = os.path.join("logs", f"pipeline_benchmark_{pipeline_mode}_{enh_label}_{timestamp}.log")
    
    # Configure logging
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        handlers=[logging.FileHandler(log_file), logging.StreamHandler()],
        force=True,
    )
    logger = logging.getLogger("pipeline_benchmark")

    # Find models
    model_paths = glob.glob(
        os.path.join(MODEL_RUNS_DIR, "**/weights/best.pt"), recursive=True
    )

    if not model_paths:
        logger.error(f"No models found in {MODEL_RUNS_DIR}")
        return

    all_results = []
    logger.info(f"Starting benchmark for {len(model_paths)} models...")
    logger.info(f"Config: Dataset=master_thermal, Mode={pipeline_mode}, Enhancer={enh_label}, Limit={max_images}")

    for model_path in model_paths:
        run_name = os.path.basename(os.path.dirname(os.path.dirname(model_path)))
        logger.info(f"\n" + "=" * 50)
        logger.info(f"EVALUATING MODEL: {run_name}")
        logger.info("=" * 50)

        try:
            logger.info(f"\n[Phase A] Running Standard Model Validation...")
            model_metrics = run_pipeline_eval(
                dataset_path=DATASET_PATH,
                model_path=model_path,
                mode="standard",
                limit=max_images,
                split=SPLIT,
            )

            logger.info(f"\n[Phase B] Running Pipeline Evaluation ({pipeline_mode} with {enhancer_type})...")
            pipeline_metrics = run_pipeline_eval(
                dataset_path=DATASET_PATH,
                model_path=model_path,
                mode=pipeline_mode,
                limit=max_images,
                split=SPLIT,
                enhancer=enhancer_type,
            )

            if pipeline_metrics and model_metrics:
                all_results.append(
                    {
                        "Model": run_name,
                        "Dataset": "master_thermal",
                        "Pipeline Mode": pipeline_mode,
                        "Enhancer Type": enh_label,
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

        except Exception as e:
            logger.error(f"Error during evaluation of {run_name}: {e}")
            raise RuntimeError(f"Hard failure: Benchmarking failed for {run_name}") from e

    if all_results:
        df = pd.DataFrame(all_results)
        logger.info("\n" + "#" * 70)
        logger.info("FINAL COMPARISON")
        logger.info("#" * 70)
        logger.info("\n" + df.to_string(index=False))

        df = df.sort_values(by="Pipeline Recall (AR)", ascending=False)
        output_csv = f"final_benchmark_report_{pipeline_mode}_{enh_label}_{timestamp}.csv"
        df.to_csv(output_csv, index=False)
        logger.info(f"\n Results saved to: {output_csv}")
        logger.info(f" Log saved to: {log_file}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate multiple trained models on the Thermal SAR Pipeline.")
    parser.add_argument(
        "--mode",
        type=str,
        choices=["adaptive", "adaptive_sr", "force_sahi"],
        default="adaptive_sr",
        help="Pipeline mode to benchmark."
    )
    parser.add_argument(
        "--enhancer",
        type=str,
        choices=["realesrgan", "swinir", "clahe"],
        default="clahe",
        help="Super-resolution enhancer type (ignored if mode is not adaptive_sr)."
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Limit number of images evaluated per model split (0 for all)."
    )

    args = parser.parse_args()
    logging.getLogger("ultralytics").setLevel(logging.ERROR)
    
    run_comprehensive_benchmark(
        pipeline_mode=args.mode,
        enhancer_type=args.enhancer,
        max_images=args.limit
    )
