import os
import sys
import glob
import yaml
import cv2
import argparse
import shutil
from pathlib import Path
from tqdm import tqdm

# Add the project root to the Python path so we can import the pipeline modules
sys.path.append(str(Path(__file__).resolve().parent.parent))

from desktop_thermal_sar_pipeline.config import PipelineConfig
from desktop_thermal_sar_pipeline.enhancer import FrameEnhancer

def upscale_dataset(yaml_path: str, output_yaml_path: str):
    print(f"Loading dataset YAML from: {yaml_path}")
    if not os.path.exists(yaml_path):
        print(f"[ERROR] Cannot find YAML file: {yaml_path}")
        return

    with open(yaml_path, "r") as f:
        data_config = yaml.safe_load(f)

    base_path = Path(data_config.get("path", "."))
    
    # Initialize the FrameEnhancer with SwinIR configuration
    print("Initializing SwinIR Enhancer...")
    import torch
    config = PipelineConfig(
        enhancer_type="swinir", 
        sr_scale=2, 
        model_device="cuda:0" if torch.cuda.is_available() else "cpu",
        half_precision=True,
        force_pytorch=True
    )
    enhancer = FrameEnhancer(config)
    enhancer._initialize()

    splits = ["train", "val", "test"]
    new_data_config = data_config.copy()
    
    total_images_processed = 0

    for split in splits:
        if split not in data_config:
            continue
        
        original_paths = data_config[split]
        if isinstance(original_paths, str):
            original_paths = [original_paths]
            
        new_paths = []
        
        for img_dir_str in original_paths:
            img_dir = base_path / img_dir_str
            if not img_dir.exists():
                print(f"[WARNING] Image directory does not exist: {img_dir}")
                continue
            
            # Replace '_sliced' with '_sliced_swinIR'
            parts = list(Path(img_dir_str).parts)
            if len(parts) > 0:
                parts[0] = parts[0].replace("_sliced", "_sliced_swinIR")
            out_img_dir = base_path / Path(*parts)
            
            # Determine label directory sibling
            lbl_dir = Path(str(img_dir).replace("images", "labels"))
            lbl_parts = list(lbl_dir.relative_to(base_path).parts)
            if len(lbl_parts) > 0:
                lbl_parts[0] = lbl_parts[0].replace("_sliced", "_sliced_swinIR")
            out_lbl_dir = base_path / Path(*lbl_parts)
            
            out_img_dir.mkdir(parents=True, exist_ok=True)
            out_lbl_dir.mkdir(parents=True, exist_ok=True)
            
            new_paths.append(str(out_img_dir.relative_to(base_path)).replace("\\", "/"))
            
            # Find all images
            images = sorted(glob.glob(os.path.join(img_dir, "*.jpg")) + 
                            glob.glob(os.path.join(img_dir, "*.png")) +
                            glob.glob(os.path.join(img_dir, "*.jpeg")))
            
            print(f"\nProcessing '{split}' split folder '{img_dir_str}' ({len(images)} images)...")
            
            for img_path in tqdm(images):
                img = cv2.imread(img_path)
                if img is None:
                    continue
                
                stem = Path(img_path).stem
                ext = Path(img_path).suffix
                
                out_img_path = out_img_dir / f"{stem}{ext}"
                out_lbl_path = out_lbl_dir / f"{stem}.txt"
                
                # Check if already processed to allow resuming
                if not out_img_path.exists():
                    enhanced, _ = enhancer.enhance(img)
                    cv2.imwrite(str(out_img_path), enhanced)
                
                # Copy label file (YOLO relative coords stay identical after uniform upscale)
                lbl_path = lbl_dir / f"{stem}.txt"
                if lbl_path.exists():
                    shutil.copy2(lbl_path, out_lbl_path)
                
                total_images_processed += 1
                
        new_data_config[split] = new_paths if len(new_paths) > 1 else new_paths[0]

    # Save new YAML
    print(f"\nSaving new dataset YAML to: {output_yaml_path}")
    with open(output_yaml_path, "w") as f:
        yaml.dump(new_data_config, f, default_flow_style=False)
    
    print(f"\nDataset upscaling complete! Processed {total_images_processed} images.")
    enhancer.release()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Upscale a sliced YOLO dataset using SwinIR.")
    parser.add_argument("--yaml", type=str, default="training_yaml_files/sliced_master_thermal.yaml",
                        help="Path to input dataset YAML.")
    parser.add_argument("--output-yaml", type=str, default="training_yaml_files/sliced_swinir_master_thermal.yaml",
                        help="Path to save the output upscaled dataset YAML.")
    
    args = parser.parse_args()
    upscale_dataset(
        yaml_path=args.yaml,
        output_yaml_path=args.output_yaml
    )
