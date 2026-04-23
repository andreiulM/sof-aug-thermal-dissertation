from ultralytics import YOLO

# Set MODE_EVOLVE to True for Genetic Hyperparameter search
# Set to False for a single Standard Training pass
MODE_EVOLVE = False 

def train_v26n_thermal():
    print(f"Initializing YOLOv26-Nano Training | Mode: {'Evolution' if MODE_EVOLVE else 'Standard'}")
    
    # Load the base Nano model
    model = YOLO("yolo26n.pt") 

    config = {
        # --- Core Training ---
        "data": "training_yaml_files/master_thermal.yaml",
        "epochs": 150,
        "imgsz": 640,           # Native information density ceiling for these sensors
        "batch": 16,            # Optimized for 8GB VRAM (Nano models are 4x lighter than Small)
        "device": 0,
        "name": "yolo26n_thermal_standard_final",
        "patience": 80,         # Increased for slow & steady convergence
        
        # --- Hardware Optimization ---
        "cache": False,          # Set to True if System RAM > 16GB for much faster training
        "workers": 4,           

        # --- Optimizer & Learning Rate ---
        "optimizer": "AdamW",   # Better for specialized thermal datasets < 10k images
        "cos_lr": True,         # Cosine annealing preserves small-target features longer
        "lr0": 0.0001,           # 10x lower to prevent early overfitting
        "weight_decay": 0.0005,

        # --- Small Object / Recall Tuning (Crucial for UAV Thermal SAR) ---
        "box": 10.0,            # Higher weight for bounding box regression
        "cls": 5.0,             # Boosted classification weight to maximize Recall ("Fact of Finding")
        "dfl": 1.5,

        # --- IR-Specific Augmentation (Optimized based on v26s experiments) ---
        "hsv_h": 0.0,           # Disable: No color information in thermal
        "hsv_s": 0.0,           # Disable: No saturation in thermal
        "hsv_v": 0.2,           # Keep: Simulates sensor gain/exposure drift
        "mosaic": 1.0,          # Vital for small targets: packs objects densely in training tiles
        "close_mosaic": 15,     # Disable mosaic for last 15 epochs to refine raw frame performance
        "scale": 0.5,           # Simulate altitude variance
        "fliplr": 0.5,
        "flipud": 0.5,          # Enables 180-deg orientation (UAV scan patterns)
        "mixup": 0.0,           # Disabled: Breaks thermal physics
        "erasing": 0.0,         # Disabled: Prevents obliterating tiny 5-pixel targets
        "translate": 0.1,
        "degrees": 0.0,
    }

    if MODE_EVOLVE:
        print("Starting Genetic Evolution (10 Iterations) - Seeking optimal hyperparameters for Thermal Domain...")
        model.evolve(**config, iterations=10)
    else:
        print("Starting Standard Training Pass...")
        results = model.train(**config)
        print(f"\nTraining complete! Results saved to: {results.save_dir}")

if __name__ == "__main__":
    train_v26n_thermal()
