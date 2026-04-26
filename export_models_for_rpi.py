import os
import glob
from ultralytics import YOLO

def export_for_raspberry_pi():
    """
    Finds all YOLO best.pt models in the runs/detect directory
    and exports them to NCNN format, which is highly optimized 
    for ARM CPUs like the Raspberry Pi 5.
    """
    runs_dir = "runs/detect"
    model_paths = glob.glob(os.path.join(runs_dir, "**/weights/best.pt"), recursive=True)

    if not model_paths:
        print(f"❌ No models found in {runs_dir}")
        return

    print(f"🚀 Found {len(model_paths)} models. Starting NCNN export...")

    for model_path in model_paths:
        run_name = os.path.basename(os.path.dirname(os.path.dirname(model_path)))
        print(f"\n" + "="*50)
        print(f"📦 EXPORTING MODEL: {run_name}")
        print("="*50)
        
        try:
            model = YOLO(model_path)
            
            # Export to NCNN format
            # half=True uses FP16 quantization which often runs faster on modern ARM CPUs
            # Depending on your exact YOLO version, you may also use format="tflite"
            export_path = model.export(
                format="ncnn", 
                half=True,       # FP16 quantization
                imgsz=640,       # Fixed image size is required for NCNN
                device="cpu"
            )
            print(f"✅ Export successful: {export_path}")
            
        except Exception as e:
            print(f"⚠️ Failed to export {run_name}: {e}")

if __name__ == "__main__":
    export_for_raspberry_pi()
