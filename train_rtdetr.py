from ultralytics import RTDETR

# Set MODE_EVOLVE to True for Genetic Hyperparameter search (Extremely Slow for Transformers)
# Set to False for a single Standard Training pass
MODE_EVOLVE = False 

def train_hit_uav_rtdetr():
    print(f"Initializing RT-DETR-L Training | Mode: {'Evolution' if MODE_EVOLVE else 'Standard'}")
    
    # Load the RT-DETR Large model (the backbone uses ResNet/HGNet combined with transformer layers)
    model = RTDETR("rtdetr-l.pt")

    config = {
        # --- Core ---
        "data": "master_thermal.yaml",
        "epochs": 200,
        "imgsz": 640,           # Keep at 640 since we use SAHI in inference
        "batch": 8,             # Transformers are extremely VRAM hungry (Reduced from 16 to 8 for the RTX 5070)
        "device": 0,
        "name": "rtdetr_l_thermal_sar",
        "patience": 60,
        "deterministic": False, # RT-DETR uses an operation grid_sampler_2d which is not deterministic: no point in forcing it
        
        # --- GPU/CPU Hardware Optimizations ---
        "cache": False,          
        "workers": 4,
        "nbs": 64,              # NEW: Gradient Accumulation — simulates batch=64 (accumulates 8 steps of batch=8)

        # --- Transfer Learning Strategy ---
        "freeze": 10,           # NEW: Freeze first 10 backbone layers (preserves COCO edge/texture features)
        "dropout": 0.1,         # NEW: Prevents overfitting on 7.5k thermal images

        # --- Optimizer (Run2: lr0=1e-4, wd=1e-4) ---
        "optimizer": "AdamW",   # prevents auto-fallback to SGD (bad for transformers)
        "cos_lr": True,         # Cosine annealing
        "lr0": 0.00005,         # HALVED (prev: 0.0001): Slower descent prevents early overfitting
        "weight_decay": 0.0005, # UP (prev: 0.0001): Stronger L2 regularization combats memorization
        "warmup_epochs": 5,     # UP (prev: 3): Gives frozen backbone time to stabilize before head learns

        # --- Recall-First Loss Weights ---
        # Run1: box=7.5, cls=10, iou=1.0 → Recall collapsed from cls dominance
        # Run2: box=15.0, cls=2.5, iou=0.7, dfl=2.0 → Recall peaked 0.62, still overfits
        "box": 7.5,            # RESET TO DEFAULT: Let the model find its own box balance
        "cls": 1.0,            # DEFAULT (prev: 2.5/10.0): With frozen backbone, less pressure needed
        "iou": 0.5,            # LOWERED (prev: 0.7): More lenient NMS = retains borderline detections = higher Recall
        "dfl": 1.5,            # RESET TO DEFAULT (prev: 2.0): Less pressure on boundary precision

        # --- IR-Specific Augmentation ---
        "hsv_h": 0.0,          # Disable: IR sensors output intensity, not color
        "hsv_s": 0.0,          # Disable: no saturation in thermal imagery
        "hsv_v": 0.3,          # Keep: simulates sensor exposure/gain drift
        "mosaic": 1.0,         # Maximum: packs small targets densely per training tile
        "close_mosaic": 0,     # Disabled: Keep mosaic the entire time to maintain small-target density
        "scale": 0.5,          # (prev: 0.1): Helps generalize across all drone heights
        "translate": 0.15,     # Simulate UAV camera jitter/drift
        "degrees": 15.0,       # Increased to simulate heavy drone banking in wind
        "perspective": 0.001,  # Simulates varying gimbal pitch angles (altitude/approach changes)
        "fliplr": 0.5,         # Horizontal flip (standard)
        "flipud": 0.5,         # Enables 180-deg orientation (lawnmower scanning passes)
        
        # --- Disabled Physics-Breaking Augments ---
        "mixup": 0.0,          # Disabled: Translucent blending breaks thermal physics
        "erasing": 0.0,        # Disabled: Random erasing obliterates tiny SAR targets
    }

    if MODE_EVOLVE:
        print("Starting Genetic Evolution (10 Iterations) - Seeking optimal hyperparameters for Thermal Domain...")
        model.evolve(**config, iterations=10)
    else:
        print("Starting Standard Training Pass...")
        results = model.train(**config)
        print(f"\nTraining complete! Results saved to: {results.save_dir}")

if __name__ == "__main__":
    train_hit_uav_rtdetr()
