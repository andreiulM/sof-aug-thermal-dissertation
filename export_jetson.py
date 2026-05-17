import os
import logging
import argparse
from ultralytics import YOLO, RTDETR

# Setup logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger("jetson_exporter")


def export_models(models_dir: str, batch_size: int = 8):
    """
    Finds all .pt files in models_dir and exports them to TensorRT .engine format
    with dynamic batching support.
    """
    models_dir = os.path.expanduser(models_dir)
    if not os.path.exists(models_dir):
        logger.error(
            f"Directory '{models_dir}' not found. Please ensure your .pt files are there."
        )
        return

    # Find all .pt files
    pt_files = [f for f in os.listdir(models_dir) if f.endswith(".pt")]

    if not pt_files:
        logger.warning(f"No .pt files found in {models_dir}")
        return

    logger.info(
        f"Found {len(pt_files)} models to export. Target Max Batch: {batch_size}"
    )

    for pt_file in pt_files:
        model_path = os.path.join(models_dir, pt_file)
        model_name = os.path.splitext(pt_file)[0]

        logger.info(f"\n" + "=" * 60)
        logger.info(f"EXPORTING: {pt_file}")
        logger.info("=" * 60)

        try:
            # Determine model architecture from filename
            if "rtdetr" in pt_file.lower():
                logger.info("Detected RT-DETR architecture.")
                model = RTDETR(model_path)
            else:
                logger.info("Detected YOLO architecture.")
                model = YOLO(model_path)

            # Perform export
            # dynamic=True: Allows varying batch sizes and image shapes
            # batch=N: Sets the maximum batch size for the optimized engine
            export_path = model.export(
                format="engine",
                half=True,  # Use FP16 precision for Jetson Orin speedup
                simplify=True,  # Optimize ONNX graph before conversion
                dynamic=True,  # REQUIRED for efficient SAHI batching
                batch=batch_size,  # Maximum batch size
                workspace=4,  # 4GB GPU workspace for conversion
                device=0,  # Use Jetson GPU
            )

            logger.info(f"Success! Engine saved to: {export_path}")

        except Exception as e:
            logger.error(f"Failed to export {pt_file}: {e}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Export YOLO/RT-DETR models to Jetson-optimized TensorRT engines."
    )
    parser.add_argument(
        "--dir",
        type=str,
        default="~/trained_models_batched",
        help="Directory containing .pt files (default: ~/trained_models_batched)",
    )
    parser.add_argument(
        "--batch",
        type=int,
        default=8,
        help="Maximum batch size for the engine (default: 8)",
    )

    args = parser.parse_args()
    export_models(args.dir, args.batch)
