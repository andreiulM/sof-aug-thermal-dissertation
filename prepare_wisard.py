import os
import shutil
import argparse
import random

def prepare_wisard(base_wisard: str, dest_dir: str = "wisard_dataset", seed: int = 42):
    random.seed(seed)
    
    splits = ["train", "val", "test"]
    for split in splits:
        os.makedirs(os.path.join(dest_dir, "images", split), exist_ok=True)
        os.makedirs(os.path.join(dest_dir, "labels", split), exist_ok=True)
        
    print(f"Scanning {base_wisard} for thermal (IR) sequences...")
    
    # GROUPING BY SITE (Location Name) to prevent Environment Leakage
    # Pattern: DATE_LOCATION_SENSOR_MODALITY_SEQ -> 210327_Airfield_FLIR_IR_1
    sites = {} 
    
    for root, dirs, files in os.walk(base_wisard):
        if "_IR_" in root:
            folder_name = os.path.basename(root)
            parts = folder_name.split("_")
            if len(parts) < 2:
                continue
                
            # Extracts "Carnation", "Karen", "Airfield", etc.
            site_name = parts[1]
            
            images = [f for f in files if f.endswith('.jpg') or f.endswith('.png')]
            if not images:
                continue
            
            if site_name not in sites:
                sites[site_name] = []
                
            for img in images:
                img_path = os.path.join(root, img)
                base_name = os.path.splitext(img)[0]
                txt_path = os.path.join(root, base_name + ".txt")
                
                if os.path.exists(txt_path):
                    with open(txt_path, "r") as lf:
                        person_labels = [line.strip() for line in lf if line.startswith("0 ")]
                    
                    if person_labels:
                        sites[site_name].append({
                            "img": img_path,
                            "lbl_data": "\n".join(person_labels) + "\n",
                            "safe_name": f"{folder_name}___{base_name.replace(' ', '_')}"
                        })

    site_list = list(sites.keys())
    total_sites = len(site_list)
    print(f"Found {total_sites} unique geographic locations: {site_list}")
    
    if total_sites == 0:
        print("No valid sequences found. Check path.")
        return

    # Deterministic shuffle of the LOCATIONS
    # This prevents the model from "memorizing" specific backgrounds.
    random.shuffle(site_list)
    
    train_end = max(1, int(total_sites * 0.8))
    val_end = max(train_end + 1, int(total_sites * 0.9))
    
    splits_config = {
        "train": site_list[:train_end],
        "val": site_list[train_end:val_end],
        "test": site_list[val_end:]
    }
    
    for split_name, site_names in splits_config.items():
        total_imgs = sum(len(sites[s]) for s in site_names)
        print(f"--- Creating {split_name.upper()} split ---")
        print(f"Locations in this split: {site_names} ({total_imgs} images)")
        
        img_dest = os.path.join(dest_dir, "images", split_name)
        lbl_dest = os.path.join(dest_dir, "labels", split_name)
        
        count = 0
        for s_name in site_names:
            for item in sites[s_name]:
                shutil.copy2(item["img"], os.path.join(img_dest, f"{item['safe_name']}.jpg"))
                with open(os.path.join(lbl_dest, f"{item['safe_name']}.txt"), "w") as out_lf:
                    out_lf.write(item["lbl_data"])
                    
                count += 1
                if count % 1000 == 0:
                    print(f"  -> Extracted {count}/{total_imgs} images...")

    print(f"\nSuccess! Site-Agnostic Dataset is ready in `{dest_dir}/`")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare WiSARDv1 dataset for YOLO training.")
    parser.add_argument("--base-dir", type=str, required=True, help="Path to WiSARDv1 dataset root")
    parser.add_argument("--dest-dir", type=str, default="wisard_dataset", help="Output directory")
    args = parser.parse_args()
    
    prepare_wisard(args.base_dir, args.dest_dir)
