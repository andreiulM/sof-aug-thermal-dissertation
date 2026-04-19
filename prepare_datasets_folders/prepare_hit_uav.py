import os
import shutil
import random
import argparse
from pathlib import Path

def prepare_hit_uav(base_dir: str, dest_dir: str = "hit_uav_dataset", seed: int = 42):
    """
    Cleans and splits the HIT-UAV dataset at the SITE LEVEL to prevent leakage.
    """
    random.seed(seed)
    base_path = Path(base_dir)
    dest_path = Path(dest_dir)
    
    splits = ["train", "val", "test"]
    for split in splits:
        (dest_path / "images" / split).mkdir(parents=True, exist_ok=True)
        (dest_path / "labels" / split).mkdir(parents=True, exist_ok=True)

    all_valid_files = []
    
    img_subsets = ["normal_json/train", "normal_json/val", "normal_json/test"]
    lbl_dir = base_path / "yolo_labels"
    
    print(f"Scanning {base_dir}...")
    
    if not lbl_dir.exists():
        print(f"Error: Label directory {lbl_dir} does not exist.")
        return

    for img_rel in img_subsets:
        img_dir = base_path / img_rel
        if not img_dir.exists():
            print(f"  Warning: Image subset directory {img_dir} not found. Skipping.")
            continue
            
        print(f"  Processing {img_rel}...")
        for img_path in img_dir.glob("*.jpg"):
            stem = img_path.stem
            lbl_path = lbl_dir / f"{stem}.txt"
            
            if lbl_path.exists():
                person_labels = []
                with open(lbl_path, "r") as lf:
                    for line in lf:
                        if line.startswith("0 "): # Class 0: Person
                            person_labels.append(line.strip())
                
                if person_labels:
                    frame_num = int(stem.split('_')[-1])
                    all_valid_files.append({
                        "img": img_path,
                        "lbl_data": "\n".join(person_labels) + "\n",
                        "name": img_path.name,
                        "frame": frame_num
                    })

    all_valid_files.sort(key=lambda x: x["frame"])
    sequences = []
    if all_valid_files:
        current_seq = [all_valid_files[0]]
        for i in range(1, len(all_valid_files)):
            curr = all_valid_files[i]
            prev = all_valid_files[i-1]
            if curr["frame"] - prev["frame"] > 100:
                sequences.append(current_seq)
                current_seq = [curr]
            else:
                current_seq.append(curr)
        sequences.append(current_seq)
        
    print(f"Discovered {len(sequences)} globally independent continuous video sequences.")
    
    site_data = {f"seq_{i}": seq for i, seq in enumerate(sequences)}

    site_list = sorted(list(site_data.keys()))
    total_sites = len(site_list)
    print(f"Grouped into {total_sites} True Sequence Sites in HIT-UAV.")
    
    if total_sites == 0:
        print("Error: No HIT-UAV data found with 'Person' labels. Check your --base-dir.")
        return

    random.shuffle(site_list)
    
    train_end = max(1, int(total_sites * 0.8))
    val_end = max(train_end + 1, int(total_sites * 0.9))
    
    splits_config = {
        "train": site_list[:train_end],
        "val": site_list[train_end:val_end],
        "test": site_list[val_end:]
    }
    
    for split_name, sites in splits_config.items():
        total_imgs = sum(len(site_data[s]) for s in sites)
        print(f"Exporting {split_name.upper()}: Sites {sites} ({total_imgs} images)")
        
        img_dest_dir = dest_path / "images" / split_name
        lbl_dest_dir = dest_path / "labels" / split_name
        
        for s in sites:
            for item in site_data[s]:
                shutil.copy2(item["img"], img_dest_dir / item["name"])
                with open(lbl_dest_dir / f"{Path(item['name']).stem}.txt", "w") as out_f:
                    out_f.write(item["lbl_data"])

    print(f"\nSuccess: HIT-UAV is now Site-Agnostic in `{dest_dir}/`")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Clean and Split HIT-UAV at the Site Level.")
    parser.add_argument("--base-dir", type=str, required=True, 
                        help="Path to official HIT-UAV root (containing normal_json/ and yolo_labels/)")
    parser.add_argument("--dest-dir", type=str, default="hit_uav_dataset", 
                        help="Where to save the clean dataset")
    parser.add_argument("--seed", type=int, default=42)
    
    args = parser.parse_args()
    prepare_hit_uav(args.base_dir, args.dest_dir, args.seed)
