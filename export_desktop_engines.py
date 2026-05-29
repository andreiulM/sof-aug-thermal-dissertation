import os
import shutil
from pathlib import Path
from ultralytics import YOLO

def export_models():
    # Base directory where YOLO runs are saved
    runs_dir = Path('runs/detect')
    
    # Target directories for the exported engines
    output_dir = Path('desktop_engines')
    batch_1_dir = output_dir / 'batch_1'
    dynamic_dir = output_dir / 'dynamic'
    
    # Create target directories if they don't exist
    batch_1_dir.mkdir(parents=True, exist_ok=True)
    dynamic_dir.mkdir(parents=True, exist_ok=True)
    
    # Find all best.pt files
    # The glob pattern matches: runs/detect/<model_name>/weights/best.pt
    best_pt_files = list(runs_dir.glob('*/weights/best.pt'))
    
    if not best_pt_files:
        print(f"No best.pt files found in {runs_dir}\\*\\weights\\")
        return
        
    print(f"Found {len(best_pt_files)} models to export.")
    
    for pt_file in best_pt_files:
        # Extract the model folder name (e.g., yolo26s_hit_uav_person2)
        model_name = pt_file.parent.parent.name
        
        print(f"\n--- Processing {model_name} ---")
        
        # Target engine paths
        batch_1_engine_target = batch_1_dir / f"{model_name}.engine"
        dynamic_engine_target = dynamic_dir / f"{model_name}.engine"
        
        # 1. Export with batch=1
        if not batch_1_engine_target.exists():
            print(f"Exporting {model_name} for Batch=1...")
            try:
                # Reload the model cleanly before each export
                model = YOLO(pt_file)
                
                # Ultralytics export creates the file in the same directory as the .pt file
                exported_engine_path = model.export(
                    format='engine', 
                    int8=True,       # Triggers 8-bit quantization (TensorRT utilizes optimal 8-bit cores on RTX 5070)
                    data='training_yaml_files/master_thermal.yaml', # IMPORTANT: Calibration dataset
                    dynamic=False,   # Fixed batch size
                    batch=1,         # Batch size 1
                    workspace=4      # Workspace size in GB (4GB is standard and safe, avoiding massive OOM tactics)
                )
                
                # Move and rename the exported .engine file
                shutil.move(exported_engine_path, batch_1_engine_target)
                print(f"Successfully exported and moved Batch=1 engine to {batch_1_engine_target}")
            except Exception as e:
                print(f"Failed to export {model_name} (Batch=1): {e}")
        else:
            print(f"Batch=1 engine for {model_name} already exists. Skipping.")

        # 2. Export with dynamic batching (for SAHI)
        if not dynamic_engine_target.exists():
            print(f"Exporting {model_name} for Dynamic Batching (SAHI)...")
            try:
                # Reload model to avoid any internal state issues between sequential TensorRT exports
                model = YOLO(pt_file)
                
                exported_engine_path = model.export(
                    format='engine', 
                    int8=True,       # Triggers 8-bit quantization
                    data='training_yaml_files/master_thermal.yaml', # IMPORTANT: Calibration dataset
                    dynamic=True,    # Dynamic batch/image sizes (crucial for SAHI patches)
                    workspace=8
                )
                
                # Move and rename the exported .engine file
                shutil.move(exported_engine_path, dynamic_engine_target)
                print(f"Successfully exported and moved Dynamic engine to {dynamic_engine_target}")
            except Exception as e:
                print(f"Failed to export {model_name} (Dynamic): {e}")
        else:
            print(f"Dynamic engine for {model_name} already exists. Skipping.")

    print("\n--- All exports complete! ---")

if __name__ == '__main__':
    export_models()
