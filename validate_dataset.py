import os
import glob
import yaml
import argparse


def validate_yolo_dataset(yaml_path: str):
    print(f"🔍 Validating Dataset structure via {yaml_path}...")

    if not os.path.exists(yaml_path):
        print(f"[FATAL] Cannot find YAML file: {yaml_path}")
        return

    with open(yaml_path, "r") as f:
        data_config = yaml.safe_load(f)

    splits = ["train", "val", "test"]
    errors = 0
    warnings = 0

    for split in splits:
        if split not in data_config:
            continue

        paths = data_config[split]
        if isinstance(paths, str):
            paths = [paths]

        print(f"\n--- Checking [{split.upper()}] split ---")
        for img_dir in paths:
            if not os.path.exists(img_dir):
                print(f"[ERROR] Image directory missing: {img_dir}")
                errors += 1
                continue

            lbl_dir = img_dir.replace("images", "labels")
            if not os.path.exists(lbl_dir):
                print(f"[ERROR] Corresponding label directory missing: {lbl_dir}")
                errors += 1
                continue

            images = glob.glob(os.path.join(img_dir, "*.jpg")) + glob.glob(
                os.path.join(img_dir, "*.png")
            )
            print(f"Scanning {len(images)} images in {img_dir}...")

            if len(images) == 0:
                print(f"[WARNING] No images found in {img_dir}")
                warnings += 1

            for img_path in images:
                base = os.path.splitext(os.path.basename(img_path))[0]
                lbl_path = os.path.join(lbl_dir, base + ".txt")

                if not os.path.exists(lbl_path):
                    print(f"[WARNING] Unlabeled image (no .txt): {base}")
                    warnings += 1
                    continue

                with open(lbl_path, "r") as lf:
                    for line_idx, line in enumerate(lf, 1):
                        parts = line.strip().split()
                        if not parts:
                            continue

                        if len(parts) != 5:
                            print(
                                f"[ERROR] {lbl_path}:{line_idx} - Needs 5 values, got {len(parts)}: '{line.strip()}'"
                            )
                            errors += 1
                            continue

                        cls_id, x, y, w, h = parts

                        if int(cls_id) != 0:
                            print(
                                f"[ERROR] {lbl_path}:{line_idx} - Invalid class {cls_id} (expected 0)."
                            )
                            errors += 1

                        for val_name, val in zip(["x", "y", "w", "h"], [x, y, w, h]):
                            f_val = float(val)
                            if f_val < 0.0 or f_val > 1.0:
                                print(
                                    f"[ERROR] {lbl_path}:{line_idx} - Coordinate '{val_name}' out of bounds [0, 1]: {f_val}"
                                )
                                errors += 1

    print("\n" + "=" * 50)
    print(f"Validation Complete | Errors: {errors} | Warnings: {warnings}")
    print("=" * 50)
    if errors == 0:
        print("✔️ Dataset is  ready for YOLO training")
    else:
        print("❌ CRITICAL: Fix the errors above before training")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Pre-flight check for YOLO dataset integrity."
    )
    parser.add_argument(
        "--yaml",
        type=str,
        default="training_yaml_files/master_thermal.yaml",
        help="Path to your dataset YAML config.",
    )
    args = parser.parse_args()

    validate_yolo_dataset(args.yaml)
