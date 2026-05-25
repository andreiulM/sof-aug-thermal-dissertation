import os
import sys
import yaml
import glob
import argparse
import random
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms.functional as TF
from PIL import Image

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from jetson_pipeline.swinir_arch import build_swinir_light_x2

class ThermalSRDataset(Dataset):
    def __init__(self, master_yaml_path, patch_size=128, scale=2):
        self.patch_size = patch_size
        self.scale = scale
        with open(master_yaml_path, 'r') as f:
            data = yaml.safe_load(f)
        
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(master_yaml_path)))
        train_dirs = data.get('train', [])
        if isinstance(train_dirs, str): 
            train_dirs = [train_dirs]
            
        self.images = []
        for d in train_dirs:
            full_dir = os.path.join(base_dir, d)
            for ext in ('*.jpg', '*.png', '*.jpeg'):
                self.images.extend(glob.glob(os.path.join(full_dir, ext)))

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img = Image.open(self.images[idx]).convert('RGB')
        w, h = img.size
        
        if w < self.patch_size or h < self.patch_size:
            img = TF.resize(img, [max(h, self.patch_size), max(w, self.patch_size)])
            w, h = img.size
        
        i = random.randint(0, h - self.patch_size)
        j = random.randint(0, w - self.patch_size)
        hr_patch = TF.crop(img, i, j, self.patch_size, self.patch_size)
        
        lr_size = self.patch_size // self.scale
        lr_patch = TF.resize(hr_patch, [lr_size, lr_size], interpolation=TF.InterpolationMode.BICUBIC)
        
        if random.random() < 0.5:
            hr_patch = TF.hflip(hr_patch)
            lr_patch = TF.hflip(lr_patch)
            
        if random.random() < 0.5:
            hr_patch = TF.vflip(hr_patch)
            lr_patch = TF.vflip(lr_patch)
            
        return TF.to_tensor(lr_patch), TF.to_tensor(hr_patch)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--yaml', type=str, default='training_yaml_files/master_thermal.yaml')
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--epochs', type=int, default=500)
    parser.add_argument('--lr', type=float, default=2e-4)
    parser.add_argument('--pretrained', type=str, default='weights/002_lightweightSR_DIV2K_s64w8_SwinIR-S_x2.pth')
    parser.add_argument('--save-dir', type=str, default='weights')
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = build_swinir_light_x2()
    
    if os.path.exists(args.pretrained):
        print(f"Loading pretrained weights from {args.pretrained}")
        state_dict = torch.load(args.pretrained, map_location='cpu')
        if 'params' in state_dict:
            state_dict = state_dict['params']
        model.load_state_dict(state_dict, strict=True)
        
    model = model.to(device)
    
    yaml_path = os.path.abspath(args.yaml)
    dataset = ThermalSRDataset(yaml_path, patch_size=128, scale=2)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True)

    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    criterion = nn.L1Loss()
    
    os.makedirs(args.save_dir, exist_ok=True)
    
    print(f"Starting SwinIR training on {len(dataset)} images for {args.epochs} epochs")
    try:
        for epoch in range(args.epochs):
            model.train()
            total_loss = 0
            for lr, hr in dataloader:
                lr, hr = lr.to(device), hr.to(device)
                
                optimizer.zero_grad()
                sr = model(lr)
                loss = criterion(sr, hr)
                loss.backward()
                optimizer.step()
                
                total_loss += loss.item()
                
            avg_loss = total_loss / len(dataloader)
            print(f"Epoch [{epoch+1}/{args.epochs}], Loss: {avg_loss:.6f}, LR: {scheduler.get_last_lr()[0]:.2e}")
            
            scheduler.step()
            
            if (epoch + 1) % 10 == 0:
                save_path = os.path.join(args.save_dir, f'swinir_thermal_e{epoch+1}.pth')
                torch.save(model.state_dict(), save_path)
                print(f"Saved checkpoint: {save_path}")
                
    except KeyboardInterrupt:
        print("\nTraining interrupted by user. Saving current weights...")
        save_path = os.path.join(args.save_dir, 'swinir_thermal_interrupted.pth')
        torch.save(model.state_dict(), save_path)
        print(f"Saved to {save_path}")

if __name__ == '__main__':
    main()
