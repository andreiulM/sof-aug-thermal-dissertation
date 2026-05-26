import argparse
import csv
import logging
import os
import time

from jetson_pipeline.evaluate_engine import evaluate_single_engine, find_eval_models

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger("complete_benchmark")

def run_complete_benchmark():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="wisard_dataset")
    parser.add_argument("--models_dir", type=str, default="../trained_models")
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    engine_models = find_eval_models(args.models_dir)
    if not engine_models:
        logger.error("No .engine models found in %s", args.models_dir)
        exit(1)

    logger.info("Complete Benchmark started! Found %d models to evaluate.", len(engine_models))
    
    enhancers = ["bicubic", "dnn", "swinir"]
    results_by_enhancer = {e: [] for e in enhancers}

    for m_path in engine_models:
        logger.info("\n" + "=" * 60)
        logger.info("COMPLETELY EVALUATING MODEL: %s", os.path.basename(m_path))
        logger.info("=" * 60)

        # 1. Run Phase A (Engine Only) exactly once
        logger.info("\n[Phase A] Running Standard Model Baseline (Once)...")
        args.engine_only = True
        args.mode = "adaptive"  # Ignored anyway since engine_only=True
        args.enhancer = "bicubic" # Ignored anyway
        
        model_metrics = evaluate_single_engine(args, m_path)
        if not model_metrics:
            logger.error("Phase A failed or returned no detections for %s. Skipping.", m_path)
            continue

        # Convert baseline metrics to floats for calculation
        try:
            m_recall = float(model_metrics['recall'])
            m_recall50 = float(model_metrics['recall50'])
            m_map50 = float(model_metrics['mAP_50'])
        except (KeyError, ValueError):
            logger.warning("Missing or invalid baseline metrics for %s", m_path)
            continue

        # 2. Run Phase B for each enhancer
        args.engine_only = False
        args.mode = "adaptive_sr"
        
        for enhancer in enhancers:
            logger.info("\n[Phase B] Evaluating Pipeline with %s...", enhancer)
            args.enhancer = enhancer
            
            pipeline_metrics = evaluate_single_engine(args, m_path)
            if not pipeline_metrics:
                logger.warning("Pipeline evaluation failed for %s with %s", m_path, enhancer)
                continue
                
            try:
                p_recall = float(pipeline_metrics['recall'])
                p_recall50 = float(pipeline_metrics['recall50'])
                p_map50 = float(pipeline_metrics['mAP_50'])
            except (KeyError, ValueError):
                logger.warning("Missing or invalid pipeline metrics for %s with %s", m_path, enhancer)
                continue

            # Combine metrics
            res_dict = {
                "Model": os.path.basename(m_path),
                "Pipeline Mode": args.mode,
                "Enhancer Type": enhancer,
                "Model Recall (AR)": f"{m_recall:.3f}",
                "Model Recall@0.50": f"{m_recall50:.3f}",
                "Model mAP@0.50": f"{m_map50:.3f}",
                "Pipeline Recall (AR)": f"{p_recall:.3f}",
                "Pipeline Recall@0.50": f"{p_recall50:.3f}",
                "Pipeline mAP@0.50": f"{p_map50:.3f}",
                "Pipeline Latency (ms)": pipeline_metrics['avg_latency_ms'],
                "Pipeline FPS": pipeline_metrics['fps'],
                "Pipeline Boost (Recall AR)": f"{(p_recall - m_recall):.3f}",
                "Pipeline Boost (Recall@0.50)": f"{(p_recall50 - m_recall50):.3f}",
                "Pipeline Boost (mAP@0.50)": f"{(p_map50 - m_map50):.3f}",
            }
            
            # Add power stats from pipeline phase
            for k, v in pipeline_metrics.items():
                if k not in ["model_name", "avg_latency_ms", "fps", "mAP_50", "mAP_50_95", "recall", "recall50"]:
                    res_dict[f"Pipeline {k}"] = v

            results_by_enhancer[enhancer].append(res_dict)

    # 3. Save separate CSVs
    TIMESTAMP = time.strftime("%Y%m%d_%H%M%S")
    output_dir = f"complete_benchmark_{TIMESTAMP}"
    os.makedirs(output_dir, exist_ok=True)

    for enhancer, results in results_by_enhancer.items():
        if not results:
            continue
            
        csv_filename = os.path.join(output_dir, f"jetson_complete_evaluation_{enhancer}.csv")
        
        # Sort by Pipeline Recall descending
        try:
            results = sorted(results, key=lambda x: float(x["Pipeline Recall (AR)"]), reverse=True)
        except Exception:
            pass
            
        fieldnames = set()
        for res in results:
            fieldnames.update(res.keys())
        sorted_fields = sorted(list(fieldnames))
        
        # Bring key columns to the front
        priority_cols = [
            "Model", "Pipeline Mode", "Enhancer Type", 
            "Model Recall (AR)", "Model Recall@0.50", "Model mAP@0.50",
            "Pipeline Recall (AR)", "Pipeline Recall@0.50", "Pipeline mAP@0.50",
            "Pipeline Boost (Recall AR)", "Pipeline Boost (Recall@0.50)", "Pipeline Boost (mAP@0.50)",
            "Pipeline Latency (ms)", "Pipeline FPS"
        ]
        final_fields = []
        for col in priority_cols:
            if col in sorted_fields:
                final_fields.append(col)
                sorted_fields.remove(col)
        final_fields.extend(sorted_fields)

        with open(csv_filename, "w", newline="", encoding="utf-8") as f_res:
            writer = csv.DictWriter(f_res, fieldnames=final_fields)
            writer.writeheader()
            writer.writerows(results)
            
        logger.info("Saved %s results to %s", enhancer.upper(), csv_filename)

    logger.info("Complete Benchmark complete!")

if __name__ == "__main__":
    run_complete_benchmark()
