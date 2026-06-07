from ultralytics import RTDETR

# Set MODE_EVOLVE to True for Genetic Hyperparameter search (Extremely Slow for Transformers)
# Set to False for a single Standard Training pass
MODE_EVOLVE = False


def train_hit_uav_rtdetr():
    print(
        f"Initializing RT-DETR-L Training | Mode: {'Evolution' if MODE_EVOLVE else 'Standard'}"
    )

    # Load the absolute best checkpoint from the previous early-stopped run
    model = RTDETR(
        "runs/detect/rtdetr_l_thermal_sar_3datasets_adjusted/weights/best.pt"
    )

    config = {
        # --- Core [RUN HISTORY: R1=640/NoScale | R2=640/NoScale | R3=640/NoScale] ---
        "data": "training_yaml_files/master_thermal.yaml",
        "epochs": 10,  # Final tuning pass
        "imgsz": 640,  # Ultralytics automatically handles the 640x512 aspect ratio internally; requires a single int for training
        "multi_scale": False,  # RUN-4: Enabled (Robust to any altitude)
        "batch": 4,  # Lowered to 4 for VRAM safety; gradient accumulation handles the rest
        "device": 0,
        "resume": False,  # Start a fresh fine-tuning run from best.pt
        "name": "rtdetr_l_thermal_sar_3datasets_final_tuning",
        "patience": 10,  # Short patience for a short run
        "deterministic": False,  # RT-DETR uses an operation grid_sampler_2d which is not deterministic: no point in forcing it
        # --- GPU/CPU Hardware Optimizations ---
        "amp": True,  # Enable FP16 mixed precision to save VRAM and speed up training
        "half": True,  # Save validation and export weights in FP16 format
        "cache": False,
        "workers": 4,
        "nbs": 64,  # Gradient accumulation nominal batch size (simulates batch=64)
        # --- Transfer Learning Strategy [RUN HISTORY: R1/R2=None | R3=Freeze-10/Dropout-0.1] ---
        "freeze": 10,  # Regularize and preserve features by freezing backbone layers
        "dropout": 0.1,  # Keeping 0.1 from R3 (Proven to stabilize Precision)
        # --- Optimizer [RUN HISTORY: R1=SGD/1e-4 | R2=AdamW/1e-4 | R3=AdamW/5e-5] ---
        "optimizer": "AdamW",  # (From Run3) mandatory for Transformers
        "cos_lr": True,  # Cosine annealing
        "lr0": 0.00003,  # Lower learning rate to prevent forgetting with noisy RGBT data
        "weight_decay": 0.0005,  # 5e-4 (From R3)
        "warmup_epochs": 0,  # No warmup needed for final tuning
        # --- Loss Weights [RUN HISTORY: R1=Cls-10/Box-7.5 | R2=Cls-2.5/Box-15.0 | R3=Cls-1.0/Box-7.5] ---
        "box": 10.0,  # High box regression loss weight for localization
        "cls": 1.0,  # Lower classification loss weight to mitigate label noise
        "iou": 0.45,  # 0.45
        "dfl": 1.5,  # 1.5
        # --- Augmentations [FINAL TUNING MODE] ---
        # --- IR-Specific Augmentation ---
        "hsv_h": 0.0,  # Disable: IR sensors output intensity, not color
        "hsv_s": 0.0,  # Disable: no saturation in thermal imagery
        "hsv_v": 0.0,  # Disable for final tuning
        "mosaic": 0.0,  # DISABLED for final tuning (train on true image distribution)
        "close_mosaic": 0,
        "scale": 0.0,  # Disable scaling for final tuning
        "translate": 0.0,  # Disable translation for final tuning
        "degrees": 15.0,  # Increased to simulate heavy drone banking in wind
        "perspective": 0.001,  # Simulates varying gimbal pitch angles (altitude/approach changes)
        "fliplr": 0.5,  # Horizontal flip (standard)
        "flipud": 0.5,  # Enables 180-deg orientation (lawnmower scanning passes)
        # --- Disabled Physics-Breaking Augments ---
        "mixup": 0.0,  # Disabled: Translucent blending breaks thermal physics
        "erasing": 0.0,  # Disabled: Random erasing obliterates tiny SAR targets
    }

    if MODE_EVOLVE:
        print(
            "Starting Genetic Evolution (10 Iterations) - Seeking optimal hyperparameters for Thermal Domain..."
        )
        model.evolve(**config, iterations=10)
    else:
        print("Starting Standard Training Pass...")
        results = model.train(**config)
        print(f"\nTraining complete! Results saved to: {results.save_dir}")


if __name__ == "__main__":
    train_hit_uav_rtdetr()
