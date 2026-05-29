import os
import shutil
from pathlib import Path
from ultralytics import RTDETR


def export_models():
    # Base directory where YOLO runs are saved
    runs_dir = Path("runs/detect")

    # Target directories for the exported engines (Separate folder to preserve INT8 comparisons if needed)
    output_dir = Path("desktop_engines/rtdetr_fp16")
    batch_1_dir = output_dir / "batch_1"
    dynamic_dir = output_dir / "dynamic"

    # Create target directories if they don't exist
    batch_1_dir.mkdir(parents=True, exist_ok=True)
    dynamic_dir.mkdir(parents=True, exist_ok=True)

    # Specific RT-DETR models to re-export in FP16 to fix TensorRT Transformer compilation issues
    rtdetr_models = [
        "rtdetr_l_thermal_sar",
        "rtdetr_l_thermal_sar2",
        "rtdetr_l_thermal_sar3",
    ]

    print(f"Found {len(rtdetr_models)} RT-DETR models to export to FP16.")

    for model_name in rtdetr_models:
        pt_file = runs_dir / model_name / "weights" / "best.pt"

        if not pt_file.exists():
            print(f"Skipping {model_name} (best.pt not found)")
            continue

        print(f"\n--- Processing {model_name} ---")

        # Target engine paths
        batch_1_engine_target = batch_1_dir / f"{model_name}.engine"
        dynamic_engine_target = dynamic_dir / f"{model_name}.engine"

        # 1. Export with batch=1 (Static Shapes for maximum latency performance)
        if not batch_1_engine_target.exists():
            print(f"Exporting {model_name} for Batch=1 (FP16)...")
            try:
                # Reload the model cleanly before each export
                model = RTDETR(pt_file)

                # Export explicitly disabling INT8 and enabling FP16
                exported_engine_path = model.export(
                    format="engine",
                    int8=False,  # Disabled: INT8 crushes Transformer attention mechanisms
                    half=True,  # Enabled: FP16 preserves precision while accelerating execution
                    dynamic=False,  # Fixed batch size
                    batch=1,  # Batch size 1
                    workspace=4,  # Workspace size in GB
                )

                # Move and rename the exported .engine file
                shutil.move(exported_engine_path, batch_1_engine_target)
                print(
                    f"Successfully exported and moved Batch=1 FP16 engine to {batch_1_engine_target}"
                )
            except Exception as e:
                print(f"Failed to export {model_name} (Batch=1): {e}")
        else:
            print(f"Batch=1 FP16 engine for {model_name} already exists. Skipping.")

        # 2. Export with dynamic batching (Dynamic Shapes crucial for SAHI slicing)
        if not dynamic_engine_target.exists():
            print(f"Exporting {model_name} for Dynamic Batching / SAHI (FP16)...")
            try:
                # Reload model to avoid any internal state issues between sequential TensorRT exports
                model = RTDETR(pt_file)

                exported_engine_path = model.export(
                    format="engine",
                    int8=False,
                    half=True,
                    dynamic=True,  # Dynamic batch/image sizes (crucial for SAHI patches)
                    workspace=8,
                )

                # Move and rename the exported .engine file
                shutil.move(exported_engine_path, dynamic_engine_target)
                print(
                    f"Successfully exported and moved Dynamic FP16 engine to {dynamic_engine_target}"
                )
            except Exception as e:
                print(f"Failed to export {model_name} (Dynamic): {e}")
        else:
            print(f"Dynamic FP16 engine for {model_name} already exists. Skipping.")

    print("\n--- All RT-DETR FP16 exports complete! ---")


if __name__ == "__main__":
    export_models()
