import shutil
from pathlib import Path
from ultralytics import YOLO, RTDETR

def export_batch9_engines():
    runs_dir = Path("runs/detect")
    
    # Target directory for dynamic batch=9 engines
    output_dir = Path("desktop_engines/dynamic_batch9")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 1. YOLO Nano
    model_name_n = "yolo26n_thermal_sar2"
    pt_n = runs_dir / model_name_n / "weights" / "best.pt"
    if pt_n.exists():
        target_n = output_dir / f"{model_name_n}.engine"
        if not target_n.exists():
            print(f"Exporting {model_name_n} with batch=9 (FP16)...")
            model = YOLO(pt_n)
            exported = model.export(
                format="engine",
                dynamic=True,
                batch=9,
                half=True,
                int8=False,
                workspace=2
            )
            shutil.move(exported, target_n)
    
    # 2. YOLO Small
    model_name_s = "yolo26s_thermal_sar_3datasets2"
    pt_s = runs_dir / model_name_s / "weights" / "best.pt"
    if pt_s.exists():
        target_s = output_dir / f"{model_name_s}.engine"
        if not target_s.exists():
            print(f"Exporting {model_name_s} with batch=9 (FP16)...")
            model = YOLO(pt_s)
            exported = model.export(
                format="engine",
                dynamic=True,
                batch=9,
                half=True,
                int8=False,
                workspace=2
            )
            shutil.move(exported, target_s)
            
    # 3. RT-DETR Large (FP16 only)
    model_name_l = "rtdetr_l_thermal_sar2"
    pt_l = runs_dir / model_name_l / "weights" / "best.pt"
    if pt_l.exists():
        target_l = output_dir / f"{model_name_l}.engine"
        if not target_l.exists():
            print(f"Exporting {model_name_l} with batch=9 (FP16)...")
            model = RTDETR(pt_l)
            exported = model.export(
                format="engine",
                dynamic=True,
                batch=9,
                half=True,
                int8=False,
                workspace=2
            )
            shutil.move(exported, target_l)

    print("Finished batch=9 FP16 exports.")

if __name__ == "__main__":
    export_batch9_engines()
