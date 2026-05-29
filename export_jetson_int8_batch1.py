import os
import logging
import argparse
from ultralytics import YOLO, RTDETR

# Setup logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger("jetson_exporter_int8")

def export_models(models_dir: str, data_yaml: str):
    """
    Exports the specific top 3 .pt files to TensorRT .engine format
    with INT8 precision and batch=1.
    """
    models_dir = os.path.expanduser(models_dir)
    if not os.path.exists(models_dir):
        logger.error(f"Directory '{models_dir}' not found.")
        return

    if not os.path.exists(os.path.expanduser(data_yaml)):
        logger.error(f"Dataset config file '{data_yaml}' not found. Required for INT8 calibration.")
        return

    # The top 3 models selected based on Jetson benchmarks
    target_models = [
        "rtdetr_l_thermal_sar2.pt",
        "yolo26n_thermal_highres_1024_adjusted2.pt",
        "yolo26s_thermal_sar_3datasets2.pt"
    ]

    for pt_file in target_models:
        model_path = os.path.join(models_dir, pt_file)
        if not os.path.exists(model_path):
            logger.warning(f"File not found: {model_path}. Skipping...")
            continue

        logger.info("\n" + "=" * 60)
        logger.info(f"EXPORTING TO INT8 (Batch=1): {pt_file}")
        logger.info("=" * 60)

        try:
            if "rtdetr" in pt_file.lower():
                logger.info("Detected RT-DETR architecture.")
                model = RTDETR(model_path)
            else:
                logger.info("Detected YOLO architecture.")
                model = YOLO(model_path)

            export_path = model.export(
                format="engine",
                int8=True,       # Natively supported by Jetson AGX Orin (Ampere architecture)
                data=data_yaml,  # Essential for INT8 calibration
                simplify=True,
                dynamic=False,   # Strictly fixed sizes for max performance
                batch=1,         # Batch = 1
                workspace=4,     # 4GB workspace for conversion
                device=0,
                opset=16,        # Downgrade to opset 16 to decompose LayerNorm for TRT 8.5
            )

            logger.info(f"Success! Engine saved to: {export_path}")

        except Exception as e:
            logger.error(f"Failed to export {pt_file}: {e}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Export top 3 YOLO/RT-DETR models to Jetson-optimized INT8 TensorRT engines."
    )
    parser.add_argument(
        "--dir",
        type=str,
        default=os.path.expanduser("~/trained_models_batched"),
        help="Directory containing the target .pt files",
    )
    parser.add_argument(
        "--data",
        type=str,
        default="training_yaml_files/wisard.yaml",
        help="Path to the dataset yaml file for INT8 calibration",
    )

    args = parser.parse_args()
    export_models(args.dir, args.data)
