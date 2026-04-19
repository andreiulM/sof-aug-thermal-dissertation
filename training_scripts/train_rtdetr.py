from ultralytics import RTDETR

# Set MODE_EVOLVE to True for Genetic Hyperparameter search (Extremely Slow for Transformers)
# Set to False for a single Standard Training pass
MODE_EVOLVE = False 

def train_hit_uav_rtdetr():
    print(f"Initializing RT-DETR-L Training | Mode: {'Evolution' if MODE_EVOLVE else 'Standard'}")
    
    # Load the RT-DETR Large model (the backbone uses ResNet/HGNet combined with transformer layers)
    model = RTDETR("rtdetr-l.pt")

    config = {
        # --- Core [RUN HISTORY: R1=640/NoScale | R2=640/NoScale | R3=640/NoScale] ---
        "data": "master_thermal.yaml",
        "epochs": 200,
        "imgsz": 800,           # RUN-4: 800px (prev R1-R3: 640px)
        "multi_scale": False,    # RUN-4: Enabled (Robust to any altitude)
        "batch": 8,             # (Uses ~9.x GB VRAM)
        "device": 0,
        "name": "rtdetr_l_thermal_sar",
        "patience": 60,
        "deterministic": False, # RT-DETR uses an operation grid_sampler_2d which is not deterministic: no point in forcing it
        
        # --- GPU/CPU Hardware Optimizations ---
        "cache": False,          
        "workers": 4,
        "nbs": 64,              # NEW: Gradient Accumulation — simulates batch=64 (accumulates 8 steps of batch=8)

        # --- Transfer Learning Strategy [RUN HISTORY: R1/R2=None | R3=Freeze-10/Dropout-0.1] ---
        "freeze": 5,            # RUN-4: Reduced to 5 (prev R3: 10)
        "dropout": 0.1,         # RUN-4: Keeping 0.1 from R3 (Proven to stabilize Precision)

        # --- Optimizer [RUN HISTORY: R1=SGD/1e-4 | R2=AdamW/1e-4 | R3=AdamW/5e-5] ---
        "optimizer": "AdamW",   # (From Run3) mandatory for Transformers
        "cos_lr": True,         # Cosine annealing
        "lr0": 0.0001,          # RUN-4: 1e-4 (Restored from R2)
        "weight_decay": 0.0005, # RUN-4: 5e-4 (From R3)
        "warmup_epochs": 5,     # RUN-4: 5 (From R3)

        # --- Loss Weights [RUN HISTORY: R1=Cls-10/Box-7.5 | R2=Cls-2.5/Box-15.0 | R3=Cls-1.0/Box-7.5] ---
        "box": 10.0,           # RUN-4: 10.0 (prev R2: 15.0 | R3: 7.5)
        "cls": 2.0,            # RUN-4: 2.0 (prev R2: 2.5 | R3: 1.0 | R1: 10.0)
        "iou": 0.45,           # RUN-4: 0.45 (prev R1/R2: 0.7-1.0 | R3: 0.5)
        "dfl": 1.5,            # RUN-4: 1.5 (prev R2: 2.0)
        
        # --- Augmentations [RUN HISTORY: R1-R3: Scale-0.1 | R4: Scale-0.5 + MultiScale] ---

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
