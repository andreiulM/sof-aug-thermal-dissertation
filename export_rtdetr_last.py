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
    batch_9_dir = output_dir / "batch_9"

    batch_1_dir.mkdir(parents=True, exist_ok=True)
    batch_9_dir.mkdir(parents=True, exist_ok=True)

    # Destination paths
    batch_1_target = batch_1_dir / f"{model_name}.engine"
    batch_9_target = batch_9_dir / f"{model_name}.engine"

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

    # 2. Export Fixed Batch=9 (FP16 Static)
    print(f"\n--- 2/2: Exporting for Fixed Batch=9 (FP16, Static Shapes for SAHI) ---")
    try:
        model = RTDETR(pt_file)
        print("Starting TensorRT compilation for Fixed Batch=9 (FP16)...")
        exported_path = model.export(
            format="engine",
            int8=False,
            half=True,
            dynamic=False,  # Fixed shapes
            batch=9,        # Fixed batch size of 9
            workspace=8,    # Workspace for compilation
        )
        
        # Move output file
        if os.path.exists(batch_9_target):
            os.remove(batch_9_target)
        shutil.move(exported_path, batch_9_target)
        print(f"[SUCCESS] Saved fixed batch=9 engine to: {batch_9_target}")
    except Exception as e:
        print(f"[ERROR] Batch=9 export failed: {e}")

    print("\nExport process completed.")

if __name__ == "__main__":
    export_rtdetr_last()
