import argparse
import subprocess
import sys
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger("run_all_benchmarks")

def run_sequencer(limit: int, slicer: str = "sahi", only_engines: bool = False, specific_model: str = None):
    import os
    import time
    sequencer_timestamp = time.strftime("%Y%m%d_%H%M%S")
    os.makedirs("logs", exist_ok=True)
    tracking_file = "logs/resolved_benchmark_models.log"
    if os.path.exists(tracking_file):
        try:
            os.remove(tracking_file)
        except OSError:
            pass

    # Defining all configurations to evaluate
    configurations = [
        {"mode": "adaptive", "enhancer": "clahe"},         # Slicing only (enhancer ignored internally)
        {"mode": "adaptive_sr", "enhancer": "clahe"},      # CLAHE Contrast Enhancement
        {"mode": "adaptive_sr", "enhancer": "swinir"},     # SwinIR lightweight SR
        {"mode": "adaptive_sr", "enhancer": "realesrgan"},  # Custom fine-tuned ESRGAN
        {"mode": "force_sahi", "enhancer": "clahe"},       # Force slicing on every frame (no enhancer is loaded/used in force_sahi mode)
    ]

    logger.info("==================================================")
    logger.info("STARTING PIPELINE BENCHMARK MASTER SEQUENCER")
    logger.info(f"Evaluating all {len(configurations)} major configs on 'master_thermal' dataset.")
    logger.info(f"Target limit per run: {limit if limit > 0 else 'All images'}")
    logger.info("==================================================")

    for i, config in enumerate(configurations, start=1):
        mode = config["mode"]
        enh = config["enhancer"]
        
        logger.info(f"\n[RUN {i}/{len(configurations)}] Launching pipeline_benchmark with Mode: {mode}, Enhancer: {enh if mode == 'adaptive_sr' else 'none'}")
        
        # Build command
        cmd = [
            sys.executable,
            "pipeline_benchmark.py",
            "--mode", mode,
            "--enhancer", enh,
            "--limit", str(limit),
            "--slicer", slicer,
            "--timestamp", sequencer_timestamp
        ]
        if only_engines:
            cmd.append("--only-engines")
        if specific_model:
            cmd.extend(["--model", specific_model])
        
        try:
            # Run the benchmark subprocess synchronously and stream output
            subprocess.run(cmd, check=True)
            logger.info(f"[RUN {i}/{len(configurations)}] Completed successfully.")
        except subprocess.CalledProcessError as e:
            logger.error(f"[RUN {i}/{len(configurations)}] Failed during execution of {mode} with {enh}: {e}")
            raise RuntimeError(f"Hard failure: Benchmarking sequencer failed on run {i}.") from e

    logger.info("\n==================================================")
    logger.info("MASTER SEQUENCER COMPLETE!")
    logger.info("All benchmark CSV files have been exported separately.")
    logger.info("==================================================")

    # Generate the weights trace manifest from actually used files
    import os
    import time
    
    tracking_file = "logs/resolved_benchmark_models.log"
    used_models = set()
    used_swinir = set()
    used_esrgan = set()
    
    if os.path.exists(tracking_file):
        with open(tracking_file, "r") as f:
            for line in f:
                line = line.strip()
                if line.startswith("MODEL:"):
                    used_models.add(line.replace("MODEL:", "").strip())
                elif line.startswith("ENHANCER:"):
                    path = line.replace("ENHANCER:", "").strip()
                    if "swinir" in path.lower():
                        used_swinir.add(path)
                    elif "esrgan" in path.lower() or "realesrgan" in path.lower():
                        used_esrgan.add(path)
                        
    logger.info("\nGenerating model weights trace manifest of ACTUALLY USED files...")
    manifest_lines = []
    manifest_lines.append("=== BENCHMARK MODEL WEIGHTS TRACE MANIFEST (ACTUALLY USED) ===")
    
    # 1. Detection models
    manifest_lines.append("\n[Actually Used Detection Models]")
    if used_models:
        for p in sorted(used_models):
            manifest_lines.append(f"  {p}")
    else:
        manifest_lines.append("  None (or no detections made)")
        
    # 2. SwinIR Weights / Engines
    manifest_lines.append("\n[Actually Used SwinIR Weights / Engines]")
    if used_swinir:
        for p in sorted(used_swinir):
            manifest_lines.append(f"  {p}")
    else:
        manifest_lines.append("  None (or SwinIR not triggered)")
        
    # 3. Real-ESRGAN Weights / Engines
    manifest_lines.append("\n[Actually Used Real-ESRGAN Weights / Engines]")
    if used_esrgan:
        for p in sorted(used_esrgan):
            manifest_lines.append(f"  {p}")
    else:
        manifest_lines.append("  None (or Real-ESRGAN not triggered)")
        
    os.makedirs("logs", exist_ok=True)
    manifest_path = os.path.join("logs", f"benchmark_weights_manifest_{sequencer_timestamp}.log")
    with open(manifest_path, "w") as f:
        f.write("\n".join(manifest_lines) + "\n")
        
    logger.info(f"Model weights trace manifest written to: {os.path.abspath(manifest_path)}")
    
    # 4. Aggregating all individual CSV outputs
    import pandas as pd
    import glob
    logger.info("\nAggregating CSV reports...")
    csv_pattern = f"final_benchmark_report_*_*_{sequencer_timestamp}.csv"
    csv_files = glob.glob(csv_pattern)
    
    if csv_files:
        df_list = []
        for csv_file in csv_files:
            try:
                df_list.append(pd.read_csv(csv_file))
            except Exception as read_exc:
                logger.warning(f"Could not read {csv_file}: {read_exc}")
        if df_list:
            aggregate_df = pd.concat(df_list, ignore_index=True)
            if "Pipeline Recall (AR)" in aggregate_df.columns:
                aggregate_df = aggregate_df.sort_values(by="Pipeline Recall (AR)", ascending=False)
            aggregate_csv_path = os.path.join("logs", f"aggregate_benchmark_report_{sequencer_timestamp}.csv")
            aggregate_df.to_csv(aggregate_csv_path, index=False)
            logger.info(f"\n[🎉] SUCCESS! Combined aggregate report written to: {os.path.abspath(aggregate_csv_path)}")
            logger.info(f"\n{aggregate_df.to_string(index=False)}")
            
            # Clean up the intermediate individual CSV reports to keep root directory tidy
            for csv_file in csv_files:
                try:
                    os.remove(csv_file)
                except OSError:
                    pass
    logger.info("==================================================")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Master sequencer to run all desktop benchmarks on the RTX 5070.")
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Limit number of images evaluated per split (0 for all, e.g. use 50 for rapid run)."
    )
    parser.add_argument(
        "--slicer",
        type=str,
        choices=["sahi", "microslicer"],
        default="microslicer",
        help="Slicer backend to use (sahi or microslicer)."
    )
    parser.add_argument(
        "--only-engines",
        action="store_true",
        help="Only evaluate models that have .engine files present in desktop_engines/dynamic_batch9."
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Path to a specific model to benchmark."
    )
    args = parser.parse_args()
    
    run_sequencer(limit=args.limit, slicer=args.slicer, only_engines=args.only_engines, specific_model=args.model)
