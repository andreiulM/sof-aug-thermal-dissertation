from ultralytics import YOLO

def train_v26n_1024():
    print("Initializing YOLOv26-Nano HIGH-RES Training (1024x1024)")
    
    # Load the base Nano model
    model = YOLO("yolo26n.pt") 

    config = {
        # --- Core Training ---
        "data": "training_yaml_files/master_thermal.yaml",
        "epochs": 150,
        "imgsz": 1024,          # Massive high-res training to capture small targets
        "batch": 16,             # Dropped to 8 to avoid OOM on the RTX 5070 at 1024x1024
        "device": 0,
        "name": "yolo26n_thermal_highres_final",
        "patience": 80,         # Increased for slow & steady convergence
        
        # --- Hardware Optimization ---
        "cache": False,          
        "workers": 8,           

        # --- Optimizer & Learning Rate ---
        "optimizer": "AdamW",   
        "cos_lr": True,         
        "lr0": 0.0001,           # 10x lower to prevent Epoch-35 overfitting
        "weight_decay": 0.0005,

        # --- Small Object / Recall Tuning ---
        # Slightly adjusted for high-res: less box loss because 1024 makes boxes physically larger on grid
        "box": 8.0,            
        "cls": 5.0,             
        "dfl": 1.5,

        # --- IR-Specific Augmentation ---
        "hsv_h": 0.0,           
        "hsv_s": 0.0,           
        "hsv_v": 0.2,           
        "mosaic": 1.0,          
        "close_mosaic": 15,     
        # Increase scale variance because 1024 zoom is massive, we want some tiny scaled-down targets
        "scale": 0.6,           
        "fliplr": 0.5,
        "flipud": 0.5,          
        "mixup": 0.0,           
        "erasing": 0.0,         
        "translate": 0.1,
        "degrees": 0.0,
    }

    print("Starting High-Resolution Standard Training Pass...")
    results = model.train(**config)
    print(f"\nTraining complete! Results saved to: {results.save_dir}")

if __name__ == "__main__":
    train_v26n_1024()
