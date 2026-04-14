import os
import shutil
import argparse
import xml.etree.ElementTree as ET

def convert_xml_to_yolo(xml_file, classes_to_keep={"person": 0, "rider": 0, "crowd": 0}):
    tree = ET.parse(xml_file)
    root = tree.getroot()
    size = root.find("size")
    width = float(size.find("width").text)
    height = float(size.find("height").text)
    
    yolo_lines = []
    for obj in root.findall("object"):
        name = obj.find("name").text
        if name in classes_to_keep:
            class_id = classes_to_keep[name]
            bndbox = obj.find("bndbox")
            xmin = float(bndbox.find("xmin").text)
            ymin = float(bndbox.find("ymin").text)
            xmax = float(bndbox.find("xmax").text)
            ymax = float(bndbox.find("ymax").text)
            
            # Normalize coordinates
            x_center = ((xmin + xmax) / 2.0) / width
            y_center = ((ymin + ymax) / 2.0) / height
            box_w = (xmax - xmin) / width
            box_h = (ymax - ymin) / height
            
            # Clip bounds to [0, 1] just in case
            x_center = max(0.0, min(1.0, x_center))
            y_center = max(0.0, min(1.0, y_center))
            box_w = max(0.0, min(1.0, box_w))
            box_h = max(0.0, min(1.0, box_h))
            
            yolo_lines.append(f"{class_id} {x_center:.6f} {y_center:.6f} {box_w:.6f} {box_h:.6f}")
            
    return yolo_lines

def prepare_rgbt(base_dir: str, dest_dir: str = "rgbt_dataset"):
    splits = ["train", "val"]
    
    print(f"Preparing RGBT-Drone-Person dataset from: {base_dir}")
    print(f"Target directory: {dest_dir}\n")
    
    for split in splits:
        os.makedirs(os.path.join(dest_dir, "images", split), exist_ok=True)
        os.makedirs(os.path.join(dest_dir, "labels", split), exist_ok=True)
        
        split_dir = os.path.join(base_dir, split)
        if not os.path.exists(split_dir):
            print(f"Split dir not found (skipping): {split_dir}")
            continue
            
        thermal_dir = os.path.join(split_dir, "thermal")
        anno_dir = os.path.join(split_dir, "annotation")
        
        if not os.path.exists(thermal_dir) or not os.path.exists(anno_dir):
            print(f"Missing 'thermal' or 'annotation' dir in {split_dir}")
            continue
            
        xml_files = [f for f in os.listdir(anno_dir) if f.endswith(".xml")]
        print(f"--- Creating {split.upper()} split ---")
        print(f"Found {len(xml_files)} XML annotations in {split}")
        
        count = 0
        for xml_f in xml_files:
            xml_path = os.path.join(anno_dir, xml_f)
            base_name = os.path.splitext(xml_f)[0]
            
            # Images are probably .jpg or .png
            img_path = os.path.join(thermal_dir, f"{base_name}.jpg")
            if not os.path.exists(img_path):
                img_path = os.path.join(thermal_dir, f"{base_name}.png")
                if not os.path.exists(img_path):
                    continue  # Image missing, skip
                    
            try:
                yolo_lines = convert_xml_to_yolo(xml_path)
            except Exception as e:
                print(f"Error parsing {xml_f}: {e}")
                continue
            
            # Only copy image if it has at least one valid object
            if yolo_lines:
                ext = os.path.splitext(img_path)[1]
                dest_img_path = os.path.join(dest_dir, "images", split, f"{base_name}{ext}")
                shutil.copy2(img_path, dest_img_path)
                
                dest_lbl_path = os.path.join(dest_dir, "labels", split, f"{base_name}.txt")
                with open(dest_lbl_path, "w") as lf:
                    lf.write("\n".join(yolo_lines) + "\n")
                    
                count += 1
                if count % 1000 == 0:
                    print(f"  -> Extracted {count} validated thermal images...")
                    
        print(f"Successfully processed {count} validated thermal images with labels for {split}.\n")
        
    print(f"Finished! RGBT thermal subset dataset is ready in `{dest_dir}/`")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare RGBT-Drone-Person dataset for YOLO training.")
    parser.add_argument("--base-dir", type=str, default=r"C:\Users\manta\Downloads\archive", help="Path to RGBT archive")
    parser.add_argument("--dest-dir", type=str, default="rgbt_dataset", help="Output directory")
    args = parser.parse_args()
    
    prepare_rgbt(args.base_dir, args.dest_dir)
