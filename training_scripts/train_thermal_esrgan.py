import os
import yaml
import glob
import subprocess
import argparse
import sys
from pathlib import Path

def parse_args():
    parser = argparse.ArgumentParser(description="Train Real-ESRGAN on YOLO Thermal Dataset")
    parser.add_argument('--prepare-only', action='store_true', help="Only prepare the meta_info.txt and exit")
    parser.add_argument('--repo-dir', type=str, default='Real-ESRGAN', help="Directory to clone Real-ESRGAN into")
    return parser.parse_args()

def prepare_dataset_meta(master_yaml_path, output_meta_path):
    print(f"[*] Reading dataset configuration from {master_yaml_path}")
    
    with open(master_yaml_path, 'r') as f:
        data = yaml.safe_load(f)
        
    base_dir = os.path.dirname(os.path.dirname(master_yaml_path)) # Parent dir of training_yaml_files
    
    train_dirs = data.get('train', [])
    if isinstance(train_dirs, str):
        train_dirs = [train_dirs]
        
    all_images = []
    
    for relative_dir in train_dirs:
        full_dir = os.path.join(base_dir, relative_dir)
        print(f"  - Scanning {full_dir}")
        if not os.path.exists(full_dir):
            print(f"  ! Warning: Directory {full_dir} does not exist. Skipping.")
            continue
            
        # Collect .jpg and .png images
        for ext in ('*.jpg', '*.png', '*.jpeg'):
            all_images.extend(glob.glob(os.path.join(full_dir, ext)))
            
    print(f"[*] Found {len(all_images)} training images across all datasets.")
    
    if len(all_images) == 0:
        print("[!] No images found! Exiting.")
        sys.exit(1)
        
    print(f"[*] Writing meta info to {output_meta_path}")
    with open(output_meta_path, 'w') as f:
        for img_path in all_images:
            # BasicSR usually just takes the absolute path or relative path
            # We will write absolute paths
            f.write(f"{os.path.abspath(img_path)}\n")
            
    return len(all_images)

def setup_real_esrgan(repo_dir):
    if not os.path.exists(repo_dir):
        print(f"[*] Cloning xinntao/Real-ESRGAN into {repo_dir}")
        subprocess.run(['git', 'clone', 'https://github.com/xinntao/Real-ESRGAN.git', repo_dir], check=True)
    else:
        print(f"[*] Real-ESRGAN repository already exists at {repo_dir}")
        
    print("[*] Installing Real-ESRGAN requirements")
    # BasicSR and basicsr setup
    subprocess.run([sys.executable, '-m', 'pip', 'install', 'basicsr', 'facexlib', 'gfpgan'], check=True)
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-r', os.path.join(repo_dir, 'requirements.txt')], check=True)
    
    # We must run python setup.py develop inside the repo
    subprocess.run([sys.executable, 'setup.py', 'develop'], cwd=repo_dir, check=True)

def main():
    args = parse_args()
    
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)
    
    master_yaml = os.path.join(project_root, 'training_yaml_files', 'master_thermal.yaml')
    meta_info_path = os.path.join(project_root, 'training_yaml_files', 'meta_info_thermal_train.txt')
    
    prepare_dataset_meta(master_yaml, meta_info_path)
    
    if args.prepare_only:
        print("[*] Prepare-only flag passed. Exiting.")
        return
        
    repo_dir = os.path.join(project_root, args.repo_dir)
    setup_real_esrgan(repo_dir)
    
    config_file = os.path.abspath(os.path.join(project_root, 'training_yaml_files', 'realesrgan_finetune.yml'))
    
    print(f"[*] Launching training with config {config_file}")
    
    # Real-ESRGAN training command
    cmd = [
        sys.executable,
        os.path.join(repo_dir, 'realesrgan', 'train.py'),
        '-opt', config_file,
        '--auto_resume'
    ]
    
    print(f"[*] Command: {' '.join(cmd)}")
    
    try:
        # Popen to stream output
        process = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in iter(process.stdout.readline, ''):
            print(line, end='')
        process.stdout.close()
        process.wait()
    except KeyboardInterrupt:
        print("[*] Training interrupted by user.")
        process.kill()

if __name__ == '__main__':
    main()
