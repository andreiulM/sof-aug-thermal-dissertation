import os
import shutil

def prepare_wisard():
    base_wisard = "WiSARDv1"
    dest_dir = "wisard_dataset"
    
    img_dir = os.path.join(dest_dir, "images", "test")
    lbl_dir = os.path.join(dest_dir, "labels", "test")
    
    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(lbl_dir, exist_ok=True)
    
    print("Scanning WiSARDv1 for thermal (IR) sequences...")
    processed = 0
    
    # Walk through the WiSARDv1 directory
    for root, dirs, files in os.walk(base_wisard):
        if "_IR_" in root:
            images = [f for f in files if f.endswith('.jpg') or f.endswith('.png')]
            
            for img in images:
                img_path = os.path.join(root, img)
                base_name = os.path.splitext(img)[0]
                txt_path = os.path.join(root, base_name + ".txt")
                
                if os.path.exists(txt_path):
                    # Prepending the directory name ensures absolute uniqueness.
                    dir_name = os.path.basename(root)
                    safe_name = f"{dir_name}___{base_name.replace(' ', '_')}"
                    
                    shutil.copy2(img_path, os.path.join(img_dir, f"{safe_name}.jpg"))
                    
                    # Ensure labels only have class 0 as "Person"
                    person_labels = []
                    with open(txt_path, "r") as lf:
                        for line in lf:
                            if line.startswith("0 "):
                                person_labels.append(line.strip())
                    
                    with open(os.path.join(lbl_dir, f"{safe_name}.txt"), "w") as out_lf:
                         out_lf.write("\n".join(person_labels) + "\n" if person_labels else "")
                    
                    processed += 1
                    if processed % 1000 == 0:
                        print(f"  -> Extracted {processed} thermal images...")

    print(f"\nDone! Extracted {processed} thermal annotated images into `{dest_dir}/`")

if __name__ == "__main__":
    prepare_wisard()
