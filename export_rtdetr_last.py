import os
import shutil
from pathlib import Path
from ultralytics import RTDETR

def export_rtdetr_last():
    # Model path
    pt_file = Path("runs/detect/rtdetr_l_thermal_sar_3datasets_final_tuning/weights/last.pt")
    model_name = "rtdetr_l_thermal_sar_3datasets_final_tuning"

    print(f"Loading RT-DETR-L checkpoint from: {pt_file}")
    if not pt_file.exists():
        print(f"[ERROR] Cannot find checkpoint file: {pt_file}")
        return

    # Output directories
    output_dir = Path("desktop_engines/rtdetr_fp16")
    batch_1_dir = output_dir / "batch_1"
    dynamic_dir = output_dir / "dynamic"

    batch_1_dir.mkdir(parents=True, exist_ok=True)
    dynamic_dir.mkdir(parents=True, exist_ok=True)

    # Destination paths
    batch_1_target = batch_1_dir / f"{model_name}.engine"
    dynamic_target = dynamic_dir / f"{model_name}.engine"

    # 1. Export Batch=1 (FP16 Static)
    print(f"\n--- 1/2: Exporting for Batch=1 (FP16, Static Shapes) ---")
    try:
        model = RTDETR(pt_file)
        print("Starting TensorRT compilation for Batch=1 (FP16)...")
        exported_path = model.export(
            format="engine",
            int8=False,     # INT8 is disabled for RT-DETR because it ruins transformer self-attention
            half=True,      # FP16 precision
            dynamic=False,  # Static shapes
            batch=1,        # Batch size 1
            workspace=4,    # Workspace in GB (Safe memory allocation)
        )
        
        # Move output file
        if os.path.exists(batch_1_target):
            os.remove(batch_1_target)
        shutil.move(exported_path, batch_1_target)
        print(f"[SUCCESS] Saved static engine to: {batch_1_target}")
    except Exception as e:
        print(f"[ERROR] Batch=1 export failed: {e}")

    # 2. Export Dynamic Batching (FP16 Dynamic)
    print(f"\n--- 2/2: Exporting for Dynamic Batching (FP16, Dynamic Shapes for SAHI) ---")
    try:
        model = RTDETR(pt_file)
        print("Starting TensorRT compilation for Dynamic Batching (FP16)...")
        exported_path = model.export(
            format="engine",
            int8=False,
            half=True,
            dynamic=True,   # Required for dynamic batch sizes used in SAHI
            workspace=8,    # Higher workspace for dynamic layout optimizations
        )
        
        # Move output file
        if os.path.exists(dynamic_target):
            os.remove(dynamic_target)
        shutil.move(exported_path, dynamic_target)
        print(f"[SUCCESS] Saved dynamic engine to: {dynamic_target}")
    except Exception as e:
        print(f"[ERROR] Dynamic export failed: {e}")

    print("\nExport process completed.")

if __name__ == "__main__":
    export_rtdetr_last()
