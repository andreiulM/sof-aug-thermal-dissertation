from ultralytics import YOLO

# Set MODE_EVOLVE to True for Genetic Hyperparameter search
# Set to False for a single Standard Training pass
MODE_EVOLVE = False 

def train_v26n_thermal_sliced():
    print(f"Initializing YOLOv26-Nano Sliced Training | Mode: {'Evolution' if MODE_EVOLVE else 'Standard'}")
    
    # Load the base Nano model
    model = YOLO("yolo26n.pt") 

    config = {
        # --- Core Training ---
        "data": "training_yaml_files/sliced_master_thermal.yaml",
        "epochs": 150,
        "imgsz": 320,           # Match the slice size (320 or 384) to accelerate training and match spatial features
        "batch": 32,            # Nano models on 320x256 slices use very little VRAM, we can increase batch size to 32
        "device": 0,
        "name": "yolo26n_thermal_sliced_final",
        "patience": 80,         # Increased for slow & steady convergence
        
        # --- Hardware Optimization ---
        "cache": False,          # Set to True if System RAM > 16GB for much faster training
        "workers": 4,           

        # --- Optimizer & Learning Rate ---
        "optimizer": "AdamW",   # Better for specialized thermal datasets
        "cos_lr": True,         # Cosine annealing preserves small-target features longer
        "lr0": 0.0001,           # 10x lower to prevent early overfitting
        "weight_decay": 0.0005,

        # --- Small Object / Recall Tuning ---
        "box": 10.0,            # Higher weight for bounding box regression
        "cls": 5.0,             # Boosted classification weight to maximize Recall
        "dfl": 1.5,

        # --- IR-Specific Augmentation ---
        "hsv_h": 0.0,           # Disable: No color information in thermal
        "hsv_s": 0.0,           # Disable: No saturation in thermal
        "hsv_v": 0.2,           # Keep: Simulates sensor gain/exposure drift
        "mosaic": 1.0,          # Vital for small targets
        "close_mosaic": 15,     # Disable mosaic for last 15 epochs
        "scale": 0.5,           # Simulate altitude variance
        "fliplr": 0.5,
        "flipud": 0.5,          # Enables 180-deg orientation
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
    train_v26n_thermal_sliced()
