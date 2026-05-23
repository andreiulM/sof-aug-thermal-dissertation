import os
import time
import pandas as pd
import logging
import argparse
import itertools
from evaluate_rpi import run_evaluation

def run_comprehensive_rpi_benchmarks(dataset_path: str, runs_dir: str, pattern: str, split: str, limit: int):
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    log_file = f"rpi_benchmark_sweep_{timestamp}.log"
    final_csv = f"final_rpi_benchmark_report_{timestamp}.csv"

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        handlers=[logging.FileHandler(log_file), logging.StreamHandler()],
        force=True,
    )
    logger = logging.getLogger("rpi_orchestrator")

    logger.info("Starting benchmark sweep")

    configs = []

    configs.append({
        "mode": "standard", "sahi_trigger": 0, "slice_w": 0, "slice_h": 0, "overlap": 0.0
    })

    trigger_sizes = [40, 60, 80]
    slice_sizes = [(384, 320), (256, 256)]
    overlaps = [0.1, 0.25]

    for trig, (sw, sh), ov in itertools.product(trigger_sizes, slice_sizes, overlaps):
        configs.append({
            "mode": "adaptive", "sahi_trigger": trig, "slice_w": sw, "slice_h": sh, "overlap": ov
        })

    for (sw, sh), ov in itertools.product(slice_sizes, overlaps):
        configs.append({
            "mode": "force_sahi", "sahi_trigger": 9999, "slice_w": sw, "slice_h": sh, "overlap": ov
        })

    all_sweep_results = []
    
    total_configs = len(configs)
    for i, cfg in enumerate(configs, start=1):
        logger.info("Sweep %d/%d: mode=%s, trigger=%s, slice=%dx%d, overlap=%s", 
                    i, total_configs, cfg['mode'], cfg['sahi_trigger'], cfg['slice_w'], cfg['slice_h'], cfg['overlap'])

        combo_csv = f"rpi_combo_sweep_{i}_{cfg['mode']}_{cfg['slice_w']}x{cfg['slice_h']}_ov{cfg['overlap']}.csv"

        try:
            results = run_evaluation(
                dataset_path=dataset_path,
                runs_dir=runs_dir,
                pattern=pattern,
                split=split,
                limit=limit,
                mode=cfg["mode"],
                sahi_trigger_size=cfg["sahi_trigger"],
                slice_width=cfg["slice_w"],
                slice_height=cfg["slice_h"],
                overlap=cfg["overlap"],
                output_csv=combo_csv
            )
            all_sweep_results.extend(results)
        except Exception as e:
            logger.error(f"Error during sweep {i}: {e}")

    if all_sweep_results:
        df = pd.DataFrame(all_sweep_results)
        df = df.sort_values(by="recall", ascending=False)
        
        logger.info("Final comprehensive results:")
        logger.info("\n" + df.to_string(index=False))

        df.to_csv(final_csv, index=False)
        logger.info(f"\nFinal aggregate report saved to: {final_csv}")
        logger.info(f"Log saved to: {log_file}")
    else:
        logger.warning("No results were generated across any sweep.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Sweep all pipeline configurations on Raspberry Pi.")
    parser.add_argument("--dataset", type=str, default="wisard_dataset")
    parser.add_argument("--runs_dir", type=str, default="runs/detect")
    parser.add_argument("--pattern", type=str, default="yolo")
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    run_comprehensive_rpi_benchmarks(
        dataset_path=args.dataset,
        runs_dir=args.runs_dir,
        pattern=args.pattern,
        split=args.split,
        limit=args.limit
    )
