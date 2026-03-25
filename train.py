from ultralytics import YOLO

# Set MODE_EVOLVE to True for Genetic Hyperparameter search (Slow: 4-6 hrs on RTX 5070)
# Set to False for a single Standard Training pass (Fast: 2 hrs)
MODE_EVOLVE = False 

def train_hit_uav():
    print(f"Initializing YOLOv26-Small Training | Mode: {'Evolution' if MODE_EVOLVE else 'Standard'}")
    
    #model = YOLO("yolo26s.pt")
    model = YOLO("runs/detect/yolo26s_thermal_sar3/weights/best.pt")

    config = {
        # --- Core ---
        "data": "master_thermal.yaml",
        "epochs": 150,
        "imgsz": 640,           # Match Jetson Orin Nano inference resolution
        "batch": 32,            # Reduced from 32 to prevent OOM during multi-scale spikes (960x960)
        "device": 0,
        "name": "yolo26s_thermal_sar4",
        "patience": 0, #40,
        
        # --- GPU/CPU Hardware Optimizations ---
        "cache": False,          # CRITICAL: Loads all 7.5k images into system RAM (No disk bottleneck)
        "workers": 8,           # Parallel dataloader threads to keep the RTX 5070 fed

        # --- Optimizer ---
        "optimizer": "AdamW",   # Better for datasets < 10k images (Train split has ~7.5k)
        "cos_lr": True,         # Cosine annealing: gentler LR decay preserves small-target features
        "lr0": 0.0001, #was 0.002 before finetuning           # Standard AdamW learning rate
        "weight_decay": 0.0005,

        # --- Loss Weights (Critical for small targets) ---
        "box": 5.0, # was 10 before finetuning. Increase box regression weight (default 7.5)
        "cls": 10.0,# 2.0 first            # High weight forces high-confidence predictions to maximize Recall

        # --- IR-Specific Augmentation ---
        "hsv_h": 0.0,          # Disable: IR sensors output intensity, not color
        "hsv_s": 0.0,          # Disable: no saturation in thermal imagery
        "hsv_v": 0.1, #0.3,          # Keep: simulates sensor exposure/gain drift
        #"mosaic": 1.0,         # Maximum: packs small targets densely per training tile
        "mosaic": 0.0,
        "close_mosaic": 0,     # Disabled: Keep mosaic the entire time to maintain small-target density
        "scale": 0.1, #0.5,          # Random rescale to simulate altitude variance
        "translate": 0.0, #0.15,     # Simulate UAV camera jitter/drift
        "degrees": 0.0, #15.0,       # Increased to simulate heavy drone banking in wind
        "perspective": 0.0, #0.001,  # Simulates varying gimbal pitch angles (altitude/approach changes)
        "fliplr": 0.5,         # Horizontal flip (standard)
        "flipud": 0.5,         # Enables 180-deg orientation (lawn mower scanning passes)
        "mixup": 0.0,          # Disabled: Translucent blending breaks thermal physics (no ghosts in IR)
        "erasing": 0.0,        # Disabled: Random erasing completely obliterates tiny 5-pixel SAR targets
    }

    if MODE_EVOLVE:
        print("Starting Genetic Evolution (10 Iterations) - Seeking optimal hyperparameters for Thermal Domain...")
        model.evolve(**config, iterations=10)
    else:
        print("Starting Standard Training Pass...")
        results = model.train(**config)
        print(f"\nTraining complete! Results saved to: {results.save_dir}")

if __name__ == "__main__":
    train_hit_uav()
