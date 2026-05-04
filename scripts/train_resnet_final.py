import os
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import rasterio
import random
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

# Add model directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'model'))
from resnet import ResNet18_27Channels, FocalLoss

class ForestDataset(Dataset):
    def __init__(self, folder, mode="train"):
        self.files = []
        self.labels = []
        self.mode = mode
        
        # Collect all files grouped by state
        state_files = {}
        for f in os.listdir(folder):
            if not f.endswith(".tif"):
                continue
            
            full_path = os.path.join(folder, f)
            label = 1 if "label_1" in f else 0
            
            # Extract state from filename
            found_state = None
            for state in ["Maharashtra", "Odisha", "MadhyaPradesh", "Karnataka", "Tamil_Nadu", "Kerala", "AndhraPradesh", "Telangana", "Gujarat", "Rajasthan"]:
                if state in f:
                    found_state = state
                    break
            
            if found_state:
                if found_state not in state_files:
                    state_files[found_state] = []
                state_files[found_state].append((full_path, label))
        
        # Collect all files and labels
        all_files = []
        all_labels = []
        for state, files in state_files.items():
            all_files.extend([f[0] for f in files])
            all_labels.extend([f[1] for f in files])
        
        # Use all data for training (no split)
        random.seed(42)
        combined = list(zip(all_files, all_labels))
        random.shuffle(combined)
        all_files, all_labels = zip(*combined)
        
        self.files = list(all_files)
        self.labels = list(all_labels)

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        with rasterio.open(self.files[idx]) as src:
            img = src.read()

        img = torch.tensor(img, dtype=torch.float32)

        img_min = img.min()
        img_max = img.max()
        if img_max > img_min:
            img = (img - img_min) / (img_max - img_min)
        else:
            img = torch.zeros_like(img)

        # Apply data augmentation during training
        noise = torch.randn_like(img) * 0.01
        img = img + noise
        img = torch.clamp(img, 0, 1)
        
        if torch.rand(1) > 0.5:
            img = torch.flip(img, [2])
        
        if torch.rand(1) > 0.5:
            img = torch.flip(img, [1])
        
        rot_k = torch.randint(0, 4, (1,)).item()
        img = torch.rot90(img, rot_k, [1, 2])

        img = F.interpolate(img.unsqueeze(0), size=(64, 64), mode='bilinear', align_corners=False).squeeze(0)
        label = torch.tensor(self.labels[idx], dtype=torch.float32)

        return img, label

def main():
    data_path = "data"
    
    # Create dataset with all data
    dataset = ForestDataset(data_path, mode="train")
    train_loader = DataLoader(dataset, batch_size=32, shuffle=True)
    
    print(f"Total dataset size: {len(dataset)}")
    print(f"Positive samples: {sum(dataset.labels)}, Negative samples: {len(dataset.labels) - sum(dataset.labels)}")
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Initialize model
    model = ResNet18_27Channels(in_channels=27).to(device)
    criterion = FocalLoss(alpha=0.25, gamma=2.0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0005, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=10, T_mult=2, eta_min=1e-6)
    
    num_epochs = 60
    best_loss = float('inf')
    patience = 15
    patience_counter = 0
    
    print(f"\n{'='*50}")
    print("Training Final ResNet Model on Full Dataset")
    print(f"{'='*50}\n")
    
    for epoch in range(num_epochs):
        model.train()
        total_loss = 0
        
        for imgs, labels in train_loader:
            imgs = imgs.to(device)
            labels = labels.to(device)
            
            outputs = model(imgs)
            loss = criterion(outputs.squeeze(), labels)
            
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            total_loss += loss.item()
        
        scheduler.step()
        
        if total_loss < best_loss:
            best_loss = total_loss
            patience_counter = 0
            torch.save(model.state_dict(), os.path.join(os.path.dirname(__file__), '..', 'models', 'final_resnet_model.pth'))
            print(f"Epoch {epoch+1}/{num_epochs}, Loss: {total_loss:.4f}, LR: {scheduler.get_last_lr()[0]:.6f} - Model saved")
        else:
            patience_counter += 1
            print(f"Epoch {epoch+1}/{num_epochs}, Loss: {total_loss:.4f}, LR: {scheduler.get_last_lr()[0]:.6f}")
        
        if patience_counter >= patience:
            print(f"Early stopping at epoch {epoch+1}")
            break
    
    print(f"\n{'='*50}")
    print("Training Complete")
    print(f"Best Loss: {best_loss:.4f}")
    print(f"Final model saved as: models/final_resnet_model.pth")
    print(f"{'='*50}")

if __name__ == "__main__":
    main()
