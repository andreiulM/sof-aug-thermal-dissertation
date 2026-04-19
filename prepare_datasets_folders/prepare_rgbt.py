import json
import os
import shutil
from pathlib import Path

def convert_coco_to_yolo(size, box):
    # bbox in COCO is [xmin, ymin, width, height]
    dw = 1. / size[0]
    dh = 1. / size[1]
    x = box[0] + box[2] / 2.0
    y = box[1] + box[3] / 2.0
    w = box[2]
    h = box[3]
    return (x * dw, y * dh, w * dw, h * dh)

def process_split(base_src, split, output_base):
    json_path = os.path.join(base_src, f"{split}_thermal.json")
    if not os.path.exists(json_path):
        print(f"Error: {json_path} not found.")
        return

    with open(json_path, 'r') as f:
        data = json.load(f)

    # 1. Identify "Strict Poison" images 
    # (those containing Riders, Crowds or Uncertain labels)
    bad_image_ids = set()
    for ann in data['annotations']:
        # 1: Rider, 2: Crowd, 3: Uncertain
        if ann.get('category_id') in [1, 2, 3]:
            bad_image_ids.add(ann['image_id'])
    
    print(f"Filtering {split}: Total {len(data['images'])} images. Skipping {len(bad_image_ids)} images with non-person/noisy labels.")

    # Create directories
    img_dir = os.path.join(output_base, "images", split)
    lbl_dir = os.path.join(output_base, "labels", split)
    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(lbl_dir, exist_ok=True)

    count_saved = 0
    for img_info in data['images']:
        img_id = img_info['id']
        
        # SKIP if it has ANY label other than 'Person'
        if img_id in bad_image_ids:
            continue
            
        file_name = img_info['file_name']
        src_img = os.path.join(base_src, split, "thermal", file_name)
        if not os.path.exists(src_img):
            continue
            
        img_anns = [a for a in data['annotations'] if a['image_id'] == img_id]
        yolo_lines = []
        for ann in img_anns:
            # We only care about Category 0 (Person)
            if ann.get('category_id') != 0:
                continue
            
            bbox = ann['bbox'] # [x,y,w,h]
            if bbox[2] <= 1 or bbox[3] <= 1: # Filter sub-pixel noise
                continue
                
            yolo_box = convert_coco_to_yolo((img_info['width'], img_info['height']), bbox)
            yolo_lines.append(f"0 {yolo_box[0]:.6f} {yolo_box[1]:.6f} {yolo_box[2]:.6f} {yolo_box[3]:.6f}\n")

        # Only save images that actually contain at least one person
        if not yolo_lines:
            continue

        shutil.copy(src_img, os.path.join(img_dir, file_name))
        
        lbl_name = os.path.splitext(file_name)[0] + ".txt"
        with open(os.path.join(lbl_dir, lbl_name), 'w') as f:
            f.writelines(yolo_lines)
        
        count_saved += 1
        if count_saved % 500 == 0:
            print(f"  Saved {count_saved} 'Strict-Person' images...")

    print(f"Finished {split}: Saved {count_saved} images.")

if __name__ == "__main__":
    # Update as needed
    RGBT_ROOT = r"C:\Users\manta\Documents\master-projects\RGBT-Dataset"
    OUTPUT_DIR = "rgbt_dataset"
    
    if os.path.exists(OUTPUT_DIR):
        print(f"Cleaning existing {OUTPUT_DIR}...")
        shutil.rmtree(OUTPUT_DIR)
        
    process_split(RGBT_ROOT, "train", OUTPUT_DIR)
    process_split(RGBT_ROOT, "val", OUTPUT_DIR)
    
    print("\nSanitization Complete! RGBT Dataset is now 'Strict Person Subset'.")
