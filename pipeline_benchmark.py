import os
import glob
import pandas as pd
import logging

# Import your evaluation modules
from evaluate_pipeline import evaluate as run_pipeline_eval
from evaluate_model import evaluate_yolo as run_model_eval

# Configuration
DATASET_PATH = "hit_uav_dataset" # Point to the root of your HIT-UAV or WiSAR dataset
MODEL_RUNS_DIR = "runs/detect"
MAX_IMAGES = 300
DEVICE = "0"
SPLIT = "test"

def run_comprehensive_benchmark():
    # 1. Gather all best.pt models
    model_paths = glob.glob(os.path.join(MODEL_RUNS_DIR, "**/weights/best.pt"), recursive=True)
    
    if not model_paths:
        print(f"❌ No models found in {MODEL_RUNS_DIR}")
        return

    all_results = []
    print(f"🚀 Starting Comprehensive Benchmark for {len(model_paths)} models...")

    for model_path in model_paths:
        run_name = os.path.basename(os.path.dirname(os.path.dirname(model_path)))
        print(f"\n" + "="*50)
        print(f"📦 EVALUATING MODEL: {run_name}")
        print("="*50)

        try:
            # --- PHASE A: PURE MODEL PERFORMANCE (STANDARD YOLO) ---
            print(f"\n[Phase A] Running Standard Model Validation...")
            model_metrics = run_model_eval(
                model_path=model_path,
                data_yaml="master_thermal.yaml", # Ensure this has the right paths
                imgsz=640
            )

            # --- PHASE B: FULL PIPELINE PERFORMANCE (ADAPTIVE SAHI) ---
            print(f"\n[Phase B] Running Adaptive SAHI Pipeline Evaluation...")
            # Using your specific evaluate function from evaluate_pipeline.py
            pipeline_metrics = run_pipeline_eval(
                dataset_path=DATASET_PATH,
                model_path=model_path,
                mode="adaptive",
                limit=MAX_IMAGES,
                split=SPLIT
            )

            if pipeline_metrics:
                all_results.append({
                    "Model": run_name,
                    "Model Recall": f"{model_metrics.get('recall', 0):.3f}",
                    "Model mAP50": f"{model_metrics.get('map50', 0):.3f}",
                    "Model Latency (ms)": f"{model_metrics.get('latency', 0):.2f}",
                    "Pipeline Recall": f"{pipeline_metrics.get('recall', 0):.3f}",
                    "Pipeline mAP50": f"{pipeline_metrics.get('map50', 0):.3f}",
                    "Pipeline Latency (ms)": f"{pipeline_metrics.get('avg_latency', 0):.2f}",
                    "SAHI Boost (Recall)": f"{(pipeline_metrics.get('recall', 0) - model_metrics.get('recall', 0)):.3f}"
                })

        except Exception as e:
            print(f"⚠️ Error during evaluation of {run_name}: {e}")
            import traceback
            traceback.print_exc()

    # 2. Results Summary
    if all_results:
        df = pd.DataFrame(all_results)
        print("\n" + "#"*70)
        print("🏆  FINAL CROSS-MODEL COMPARISON 🏆")
        print("#"*70)
        print(df.to_string(index=False))
        
        # Sort by Pipeline Recall (your main KPI)
        df = df.sort_values(by="Pipeline Recall", ascending=False)
        
        output_csv = "final_benchmark_report.csv"
        df.to_csv(output_csv, index=False)
        print(f"\n✅ Results saved to: {output_csv}")

if __name__ == "__main__":
    # Suppress excessive logging for a cleaner table output
    logging.getLogger("ultralytics").setLevel(logging.ERROR)
    run_comprehensive_benchmark()
