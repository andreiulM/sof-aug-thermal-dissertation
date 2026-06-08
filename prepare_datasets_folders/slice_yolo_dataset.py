import os
import glob
import yaml
import cv2
import argparse
import random
from pathlib import Path
from tqdm import tqdm

def slice_yolo_dataset(yaml_path: str, output_yaml_path: str, slice_w: int, slice_h: int, 
                       overlap_ratio: float, min_overlap_ratio: float, keep_empty: bool, empty_fraction: float = 0.1):
    print(f"Loading dataset YAML from: {yaml_path}")
    if not os.path.exists(yaml_path):
        print(f"[ERROR] Cannot find YAML file: {yaml_path}")
        return

    with open(yaml_path, "r") as f:
        data_config = yaml.safe_load(f)

    # We assume 'path' is in the dataset yaml, and all splits are subfolders or relative paths.
    base_path = Path(data_config.get("path", "."))
    
    # Define splits to process
    splits = ["train", "val", "test"]
    new_data_config = data_config.copy()
    
    # We will save the sliced datasets under folders named with a suffix "_sliced"
    # For example: hit_uav_dataset -> hit_uav_dataset_sliced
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
            
            # Label directory sibling
            lbl_dir = Path(str(img_dir).replace("images", "labels"))
            if not lbl_dir.exists():
                print(f"[WARNING] Corresponding label directory does not exist: {lbl_dir}")
                continue
            
            # Robust directory naming: append "_sliced" to the root directory of the path
            parts = list(Path(img_dir_str).parts)
            if len(parts) > 0:
                parts[0] = parts[0] + "_sliced"
            
            out_img_dir = base_path / Path(*parts)
            
            # Label directory path mapping
            lbl_parts = list(lbl_dir.relative_to(base_path).parts)
            if len(lbl_parts) > 0:
                lbl_parts[0] = lbl_parts[0] + "_sliced"
            out_lbl_dir = base_path / Path(*lbl_parts)
            
            out_img_dir.mkdir(parents=True, exist_ok=True)
            out_lbl_dir.mkdir(parents=True, exist_ok=True)
            
            new_paths.append(str(out_img_dir.relative_to(base_path)).replace("\\", "/"))
            
            # Find all images
            images = sorted(glob.glob(os.path.join(img_dir, "*.jpg")) + 
                            glob.glob(os.path.join(img_dir, "*.png")) +
                            glob.glob(os.path.join(img_dir, "*.jpeg")))
            
            print(f"\nProcessing '{split}' split folder '{img_dir_str}' ({len(images)} images)...")
            
            sliced_count = 0
            empty_count = 0
            
            for img_path in tqdm(images):
                img = cv2.imread(img_path)
                if img is None:
                    continue
                
                H, W, C = img.shape
                stem = Path(img_path).stem
                ext = Path(img_path).suffix
                
                # Load corresponding labels
                lbl_path = lbl_dir / f"{stem}.txt"
                boxes = []
                if lbl_path.exists():
                    with open(lbl_path, "r") as lf:
                        for line in lf:
                            parts = line.strip().split()
                            if len(parts) == 5:
                                cls_id, x_c, y_c, w_b, h_b = map(float, parts)
                                boxes.append((int(cls_id), x_c, y_c, w_b, h_b))
                
                # Compute slice coordinates
                step_w = int(slice_w * (1.0 - overlap_ratio))
                step_h = int(slice_h * (1.0 - overlap_ratio))
                
                # Generate x positions
                x_coords = []
                x = 0
                while x + slice_w < W:
                    x_coords.append(x)
                    x += step_w
                x_coords.append(max(0, W - slice_w))
                x_coords = sorted(list(set(x_coords)))
                
                # Generate y positions
                y_coords = []
                y = 0
                while y + slice_h < H:
                    y_coords.append(y)
                    y += step_h
                y_coords.append(max(0, H - slice_h))
                y_coords = sorted(list(set(y_coords)))
                
                # Perform slicing
                for yc in y_coords:
                    for xc in x_coords:
                        slice_boxes = []
                        
                        # Process labels
                        for cls_id, x_c, y_c, w_b, h_b in boxes:
                            # Convert to absolute coords
                            x1 = (x_c - w_b / 2.0) * W
                            x2 = (x_c + w_b / 2.0) * W
                            y1 = (y_c - h_b / 2.0) * H
                            y2 = (y_c + h_b / 2.0) * H
                            
                            # Calculate intersection with slice crop
                            x1_int = max(x1, xc)
                            x2_int = min(x2, xc + slice_w)
                            y1_int = max(y1, yc)
                            y2_int = min(y2, yc + slice_h)
                            
                            if x2_int > x1_int and y2_int > y1_int:
                                orig_area = (x2 - x1) * (y2 - y1)
                                int_area = (x2_int - x1_int) * (y2_int - y1_int)
                                overlap_frac = int_area / orig_area
                                
                                # Center of box
                                cx = (x1 + x2) / 2.0
                                cy = (y1 + y2) / 2.0
                                
                                # Check if center is in slice, or if intersection is large enough
                                center_in_slice = (xc <= cx < xc + slice_w) and (yc <= cy < yc + slice_h)
                                
                                if center_in_slice or (overlap_frac >= min_overlap_ratio):
                                    # Shift and clip to crop dimensions
                                    x1_new = max(0.0, x1_int - xc)
                                    x2_new = min(float(slice_w), x2_int - xc)
                                    y1_new = max(0.0, y1_int - yc)
                                    y2_new = min(float(slice_h), y2_int - yc)
                                    
                                    # Normalize to slice dimension
                                    new_xc = (x1_new + x2_new) / (2.0 * slice_w)
                                    new_yc = (y1_new + y2_new) / (2.0 * slice_h)
                                    new_w = (x2_new - x1_new) / slice_w
                                    new_h = (y2_new - y1_new) / slice_h
                                    
                                    # Check that sizes are valid
                                    if new_w > 0 and new_h > 0:
                                        slice_boxes.append((cls_id, new_xc, new_yc, new_w, new_h))
                        
                        # Decide whether to save slice
                        save_slice = False
                        if len(slice_boxes) > 0:
                            save_slice = True
                        elif keep_empty:
                            save_slice = True
                        elif random.random() < empty_fraction:
                            save_slice = True
                            
                        if save_slice:
                            slice_name = f"{stem}_slice_{yc}_{xc}"
                            out_img_path = out_img_dir / f"{slice_name}{ext}"
                            out_lbl_path = out_lbl_dir / f"{slice_name}.txt"
                            
                            # Crop and save image slice
                            crop_img = img[yc:yc + slice_h, xc:xc + slice_w]
                            cv2.imwrite(str(out_img_path), crop_img)
                            
                            # Save annotations
                            with open(out_lbl_path, "w") as out_lf:
                                for cls_id, n_xc, n_yc, n_w, n_h in slice_boxes:
                                    out_lf.write(f"{cls_id} {n_xc:.6f} {n_yc:.6f} {n_w:.6f} {n_h:.6f}\n")
                            
                            sliced_count += 1
                            if len(slice_boxes) == 0:
                                empty_count += 1
                
                # Optionally copy original full-resolution image and labels
                if args.include_original:
                    orig_dest_img = out_img_dir / f"{stem}_full{ext}"
                    orig_dest_lbl = out_lbl_dir / f"{stem}_full.txt"
                    cv2.imwrite(str(orig_dest_img), img)
                    if lbl_path.exists():
                        import shutil
                        shutil.copy2(lbl_path, orig_dest_lbl)
                    else:
                        # Create empty label file for background consistency
                        open(orig_dest_lbl, "w").close()
                    sliced_count += 1
                                
            print(f"  Saved {sliced_count} slices/images (including {empty_count} empty/background slices).")
            
        new_data_config[split] = new_paths if len(new_paths) > 1 else new_paths[0]

    # Save new YAML
    print(f"\nSaving new dataset YAML to: {output_yaml_path}")
    with open(output_yaml_path, "w") as f:
        yaml.dump(new_data_config, f, default_flow_style=False)
    
    print("\nDataset slicing complete! Done.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Slice YOLO format dataset images and labels into patches.")
    parser.add_argument("--yaml", type=str, default="training_yaml_files/master_thermal.yaml",
                        help="Path to input dataset YAML.")
    parser.add_argument("--output-yaml", type=str, default="training_yaml_files/sliced_master_thermal.yaml",
                        help="Path to save the output sliced dataset YAML.")
    parser.add_argument("--slice-w", type=int, default=320, help="Slice width (pixels).")
    parser.add_argument("--slice-h", type=int, default=256, help="Slice height (pixels).")
    parser.add_argument("--overlap", type=float, default=0.25, help="Overlap ratio between slices.")
    parser.add_argument("--min-overlap-ratio", type=float, default=0.3, 
                        help="Minimum area ratio overlap to keep a bounding box.")
    parser.add_argument("--keep-empty", action="store_true", 
                        help="If set, keeps empty patches (background tiles) with no targets.")
    parser.add_argument("--empty-fraction", type=float, default=0.1, 
                        help="Fraction of empty patches to keep randomly (e.g., 0.1 for 10 percent) if keep-empty is not set.")
    parser.add_argument("--include-original", action="store_true",
                        help="If set, includes the original full-resolution images and labels alongside the sliced ones.")
    
    args = parser.parse_args()
    slice_yolo_dataset(
        yaml_path=args.yaml,
        output_yaml_path=args.output_yaml,
        slice_w=args.slice_w,
        slice_h=args.slice_h,
        overlap_ratio=args.overlap,
        min_overlap_ratio=args.min_overlap_ratio,
        keep_empty=args.keep_empty,
        empty_fraction=args.empty_fraction
    )
