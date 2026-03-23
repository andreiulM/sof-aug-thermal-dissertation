import os
import shutil
import argparse

def prepare_dataset(base_dir: str):
    
    images_src = os.path.join(base_dir, "normal_xml", "JPEGImages")
    labels_src = os.path.join(base_dir, "yolo_labels")
    
    splits = {
        "train": os.path.join(base_dir, "normal_xml", "ImageSets", "Main", "train.txt"),
        "val": os.path.join(base_dir, "normal_xml", "ImageSets", "Main", "val.txt"),
        "test": os.path.join(base_dir, "normal_xml", "ImageSets", "Main", "test.txt")
    }

    print("Creating dataset structure for YOLOv26...")

    for split, split_file in splits.items():
        # Destination paths
        img_dest_dir = os.path.join(base_dir, "images", split)
        lbl_dest_dir = os.path.join(base_dir, "labels", split)
        
        os.makedirs(img_dest_dir, exist_ok=True)
        os.makedirs(lbl_dest_dir, exist_ok=True)

        if not os.path.exists(split_file):
            print(f"Warning: Split file {split_file} not found.")
            continue

        with open(split_file, "r") as f:
            basenames = [line.strip() for line in f.readlines() if line.strip()]

        total = len(basenames)
        print(f"Processing {total} {split} samples...")
        
        processed_count = 0
        for b_name in basenames:
            img_src_path = os.path.join(images_src, f"{b_name}.jpg")
            lbl_src_path = os.path.join(labels_src, f"{b_name}.txt")
            
            img_dest_path = os.path.join(img_dest_dir, f"{b_name}.jpg")
            lbl_dest_path = os.path.join(lbl_dest_dir, f"{b_name}.txt")

            # Validate images exist
            if not os.path.exists(img_src_path):
                continue
                
            # Filter labels (Only class 0: Person)
            person_labels = []
            if os.path.exists(lbl_src_path):
                with open(lbl_src_path, "r") as lf:
                    for line in lf:
                        if line.startswith("0 "):
                            person_labels.append(line.strip())

            with open(lbl_dest_path, "w") as lf:
                lf.write("\n".join(person_labels) + "\n" if person_labels else "")

            if not os.path.exists(img_dest_path):
                shutil.copy2(img_src_path, img_dest_path)
                
            processed_count += 1
            if processed_count % 500 == 0:
                print(f"  -> Processed {processed_count}/{total}")

        print(f"Finished {split} split. ({processed_count} files)")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare HIT-UAV dataset for YOLO training.")
    parser.add_argument("--base-dir", type=str, required=True, help="Path to HIT-UAV-Infrared-Thermal-Dataset")
    args = parser.parse_args()
    
    prepare_dataset(args.base_dir)
