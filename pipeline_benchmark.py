import os
import glob
import time
import pandas as pd
import logging
from evaluate_pipeline import evaluate as run_pipeline_eval

DATASET_PATH = "hit_uav_dataset"
MODEL_RUNS_DIR = "runs/detect"
MAX_IMAGES = 0
DEVICE = "0"
SPLIT = "test"


def run_comprehensive_benchmark():
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    log_file = f"pipeline_benchmark_{timestamp}.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        handlers=[logging.FileHandler(log_file), logging.StreamHandler()],
    )
    logger = logging.getLogger("pipeline_benchmark")

    model_paths = glob.glob(
        os.path.join(MODEL_RUNS_DIR, "**/weights/best.pt"), recursive=True
    )

    if not model_paths:
        logger.error(f"No models found in {MODEL_RUNS_DIR}")
        return

    all_results = []
    logger.info(f"Starting benchmark for {len(model_paths)} models...")

    for model_path in model_paths:
        run_name = os.path.basename(os.path.dirname(os.path.dirname(model_path)))
        logger.info(f"\n" + "=" * 50)
        logger.info(f"EVALUATING MODEL: {run_name}")
        logger.info("=" * 50)

        try:
            logger.info(f"\n[Phase A] Running Standard Model Validation...")
            from evaluate_model import evaluate_model as run_model_eval

            model_metrics = run_model_eval(
                model_path=model_path,
                data_yaml="training_yaml_files/master_thermal.yaml",
                imgsz=640,
            )

            logger.info(f"\n[Phase B] Running Adaptive SAHI Pipeline Evaluation...")
            pipeline_metrics = run_pipeline_eval(
                dataset_path=DATASET_PATH,
                model_path=model_path,
                mode="adaptive",
                limit=MAX_IMAGES,
                split=SPLIT,
            )

            if pipeline_metrics:
                all_results.append(
                    {
                        "Model": run_name,
                        "Model Recall": f"{model_metrics.results_dict['metrics/recall(B)']:.3f}",
                        "Model mAP50": f"{model_metrics.results_dict['metrics/mAP50(B)']:.3f}",
                        "Pipeline Recall": f"{pipeline_metrics.get('recall', 0):.3f}",
                        "Pipeline mAP50": f"{pipeline_metrics.get('map50', 0):.3f}",
                        "Pipeline Latency (ms)": f"{pipeline_metrics.get('avg_latency', 0):.2f}",
                        "SAHI Boost (Recall)": f"{(pipeline_metrics.get('recall', 0) - model_metrics.results_dict['metrics/recall(B)']):.3f}",
                    }
                )

        except Exception as e:
            logger.error(f"Error during evaluation of {run_name}: {e}")

    if all_results:
        df = pd.DataFrame(all_results)
        logger.info("\n" + "#" * 70)
        logger.info("FINAL COMPARISON")
        logger.info("#" * 70)
        logger.info("\n" + df.to_string(index=False))

        df = df.sort_values(by="Pipeline Recall", ascending=False)
        output_csv = f"final_benchmark_report_{timestamp}.csv"
        df.to_csv(output_csv, index=False)
        logger.info(f"\n Results saved to: {output_csv}")
        logger.info(f" Log saved to: {log_file}")


if __name__ == "__main__":
    logging.getLogger("ultralytics").setLevel(logging.ERROR)
    run_comprehensive_benchmark()
