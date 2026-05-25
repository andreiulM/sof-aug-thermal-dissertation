import argparse
import subprocess
import sys
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger("run_all_benchmarks")

def run_sequencer(limit: int):
    # Defining all configurations to evaluate
    configurations = [
        {"mode": "adaptive", "enhancer": "clahe"},         # Slicing only (enhancer ignored internally)
        {"mode": "adaptive_sr", "enhancer": "clahe"},      # CLAHE Contrast Enhancement
        {"mode": "adaptive_sr", "enhancer": "swinir"},     # SwinIR lightweight SR
        {"mode": "adaptive_sr", "enhancer": "realesrgan"},  # Custom fine-tuned ESRGAN
        {"mode": "force_sahi", "enhancer": "clahe"},       # Force SAHI slicing on every frame
    ]

    logger.info("==================================================")
    logger.info("STARTING PIPELINE BENCHMARK MASTER SEQUENCER")
    logger.info("Evaluating all 5 major configs on 'master_thermal' dataset.")
    logger.info(f"Target limit per run: {limit if limit > 0 else 'All images'}")
    logger.info("==================================================")

    for i, config in enumerate(configurations, start=1):
        mode = config["mode"]
        enh = config["enhancer"]
        
        logger.info(f"\n[RUN {i}/5] Launching pipeline_benchmark with Mode: {mode}, Enhancer: {enh if mode == 'adaptive_sr' else 'none'}")
        
        # Build command
        cmd = [
            sys.executable,
            "pipeline_benchmark.py",
            "--mode", mode,
            "--enhancer", enh,
            "--limit", str(limit)
        ]
        
        try:
            # Run the benchmark subprocess synchronously and stream output
            subprocess.run(cmd, check=True)
            logger.info(f"[RUN {i}/5] Completed successfully.")
        except subprocess.CalledProcessError as e:
            logger.error(f"[RUN {i}/5] Failed during execution of {mode} with {enh}: {e}")
            raise RuntimeError(f"Hard failure: Benchmarking sequencer failed on run {i}.") from e

    logger.info("\n==================================================")
    logger.info("MASTER SEQUENCER COMPLETE!")
    logger.info("All benchmark CSV files have been exported separately.")
    logger.info("==================================================")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Master sequencer to run all desktop benchmarks on the RTX 5070.")
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Limit number of images evaluated per split (0 for all, e.g. use 50 for rapid run)."
    )
    args = parser.parse_args()
    
    run_sequencer(limit=args.limit)
