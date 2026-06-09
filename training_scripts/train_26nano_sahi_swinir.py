from ultralytics import YOLO

# Set MODE_EVOLVE to True for Genetic Hyperparameter search
# Set to False for a single Standard Training pass
MODE_EVOLVE = False 

def train_v26n_thermal_sahi_swinir():
    print(f"Initializing YOLOv26-Nano SAHI-SwinIR Training | Mode: {'Evolution' if MODE_EVOLVE else 'Standard'}")
    
    # Load the base Nano model
    model = YOLO("yolo26n.pt") 

    config = {
        # --- Core Training ---
        "data": "training_yaml_files/sliced_swinir_master_thermal.yaml", # The dataset has been physically upscaled with SwinIR
        "epochs": 300,
        "imgsz": 640,           # The images are physically 640x512 after 2x upscaling from 320x256
        "batch": 32,            # Reduced from 256 because 640x640 tensors take ~4x more VRAM
        "device": 0,
        "name": "yolo26n_thermal_sahi_swinir",
        "patience": 100,         
        
        # --- Hardware Optimization ---
        "cache": False,          
        "workers": 4,           

        # --- Optimizer & Learning Rate ---
        "optimizer": "AdamW",   
        "cos_lr": True,         
        "lr0": 0.001,           
        "weight_decay": 0.0005,

        # --- Small Object / Recall Tuning ---
        "box": 10.0,            
        "cls": 5.0,             
        "dfl": 1.5,

        # --- IR-Specific Augmentation ---
        "hsv_h": 0.0,           
        "hsv_s": 0.0,           
        "hsv_v": 0.2,           
        "mosaic": 1.0,          
        "close_mosaic": 15,     
        "scale": 0.5,           
        "fliplr": 0.5,
        "flipud": 0.5,          
        "mixup": 0.0,           
        "erasing": 0.0,         
        "translate": 0.1,
        "degrees": 0.0,
    }

    if MODE_EVOLVE:
        print("Starting Genetic Evolution (10 Iterations)...")
        model.evolve(**config, iterations=10)
    else:
        print("Starting Standard Training Pass...")
        results = model.train(**config)
        print(f"\nTraining complete! Results saved to: {results.save_dir}")

if __name__ == "__main__":
    train_v26n_thermal_sahi_swinir()
