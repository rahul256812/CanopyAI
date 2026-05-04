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
from sklearn.model_selection import KFold
import matplotlib.pyplot as plt
import seaborn as sns

# Add model directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'model'))
from resnet import ResNet18_27Channels, FocalLoss

class ForestDataset(Dataset):
    def __init__(self, folder, mode="train", indices=None):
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
        
        # If indices are provided (for k-fold CV), use them
        if indices is not None:
            self.files = [all_files[i] for i in indices]
            self.labels = [all_labels[i] for i in indices]
        else:
            # Default 70-15-15 split for backward compatibility
            random.seed(42)
            combined = list(zip(all_files, all_labels))
            random.shuffle(combined)
            all_files, all_labels = zip(*combined)
            
            n = len(all_files)
            train_end = int(0.70 * n)
            val_end = int(0.85 * n)
            
            if mode == "train":
                self.files = list(all_files[:train_end])
                self.labels = list(all_labels[:train_end])
            elif mode == "val":
                self.files = list(all_files[train_end:val_end])
                self.labels = list(all_labels[train_end:val_end])
            elif mode == "test":
                self.files = list(all_files[val_end:])
                self.labels = list(all_labels[val_end:])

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

        if self.mode == "train":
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

def get_all_data_indices(data_path):
    """Collect all data indices grouped by state for stratified splitting."""
    state_indices = {}
    state_labels = {}
    
    for idx, f in enumerate(os.listdir(data_path)):
        if not f.endswith(".tif"):
            continue
        
        label = 1 if "label_1" in f else 0
        
        # Extract state from filename
        found_state = None
        for state in ["Maharashtra", "Odisha", "MadhyaPradesh", "Karnataka", "Tamil_Nadu", "Kerala", "AndhraPradesh", "Telangana", "Gujarat", "Rajasthan"]:
            if state in f:
                found_state = state
                break
        
        if found_state:
            if found_state not in state_indices:
                state_indices[found_state] = []
                state_labels[found_state] = []
            state_indices[found_state].append(idx)
            state_labels[found_state].append(label)
    
    return state_indices, state_labels

def main():
    data_path = "data"
    
    # Collect all data indices grouped by state
    state_indices, state_labels = get_all_data_indices(data_path)
    
    # Flatten all indices and labels for KFold
    all_indices = []
    all_labels = []
    for state, indices in state_indices.items():
        all_indices.extend(indices)
        all_labels.extend(state_labels[state])
    
    all_indices = np.array(all_indices)
    all_labels = np.array(all_labels)
    
    print(f"Total dataset size: {len(all_indices)}")
    print(f"Positive samples: {sum(all_labels)}, Negative samples: {len(all_labels) - sum(all_labels)}")
    
    # 5-Fold Cross Validation
    n_splits = 5
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    fold_results = []
    
    for fold, (train_idx, val_idx) in enumerate(kf.split(all_indices, all_labels)):
        print(f"\n{'='*50}")
        print(f"Fold {fold + 1}/{n_splits}")
        print(f"{'='*50}")
        
        # Create datasets for this fold
        train_dataset = ForestDataset(data_path, mode="train", indices=train_idx)
        val_dataset = ForestDataset(data_path, mode="val", indices=val_idx)
        
        train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
        
        print(f"Train size: {len(train_dataset)}")
        print(f"Val size: {len(val_dataset)}")
        
        # Initialize model
        model = ResNet18_27Channels(in_channels=27).to(device)
        criterion = FocalLoss(alpha=0.25, gamma=2.0)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.0005, weight_decay=0.01)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=10, T_mult=2, eta_min=1e-6)
        
        num_epochs = 60
        best_val_accuracy = 0
        patience = 15
        patience_counter = 0
        train_losses = []
        val_accuracies = []
        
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
            
            model.eval()
            val_correct = 0
            val_total = 0
            
            with torch.no_grad():
                for imgs, labels in val_loader:
                    imgs = imgs.to(device)
                    labels = labels.to(device)
                    
                    outputs = model(imgs)
                    preds = (outputs.squeeze() > 0.5).cpu().numpy()
                    val_correct += (preds == labels.cpu().numpy()).sum()
                    val_total += len(labels)
            
            val_accuracy = val_correct / val_total
            train_losses.append(total_loss)
            val_accuracies.append(val_accuracy)
            scheduler.step()
            
            if val_accuracy > best_val_accuracy:
                best_val_accuracy = val_accuracy
                patience_counter = 0
                torch.save(model.state_dict(), f'best_resnet_model_fold{fold+1}.pth')
            else:
                patience_counter += 1
            
            print(f"Epoch {epoch+1}/{num_epochs}, Loss: {total_loss:.4f}, Val Acc: {val_accuracy:.4f}, LR: {scheduler.get_last_lr()[0]:.6f}")
            
            if patience_counter >= patience:
                print(f"Early stopping at epoch {epoch+1}")
                break
        
        print(f"Fold {fold+1} Best Validation Accuracy: {best_val_accuracy:.4f}")
        
        # Evaluate on validation set for this fold
        model.load_state_dict(torch.load(f'best_resnet_model_fold{fold+1}.pth'))
        model.eval()
        
        y_true = []
        y_pred = []
        
        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs = imgs.to(device)
                outputs = model(imgs)
                preds = (outputs.squeeze() > 0.5).cpu().numpy()
                
                y_pred.extend(preds)
                y_true.extend(labels.numpy())
        
        accuracy = accuracy_score(y_true, y_pred)
        precision = precision_score(y_true, y_pred, zero_division=0)
        recall = recall_score(y_true, y_pred, zero_division=0)
        f1 = f1_score(y_true, y_pred, zero_division=0)
        
        fold_results.append({
            'fold': fold + 1,
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1
        })
        
        print(f"\nFold {fold+1} Results:")
        print(f"Accuracy: {accuracy:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall: {recall:.4f}")
        print(f"F1 Score: {f1:.4f}")
    
    # Print overall results
    print(f"\n{'='*50}")
    print("5-Fold Cross Validation Results")
    print(f"{'='*50}")
    
    accuracies = [r['accuracy'] for r in fold_results]
    precisions = [r['precision'] for r in fold_results]
    recalls = [r['recall'] for r in fold_results]
    f1s = [r['f1'] for r in fold_results]
    
    print(f"\nMean Accuracy: {np.mean(accuracies):.4f} (+/- {np.std(accuracies):.4f})")
    print(f"Mean Precision: {np.mean(precisions):.4f} (+/- {np.std(precisions):.4f})")
    print(f"Mean Recall: {np.mean(recalls):.4f} (+/- {np.std(recalls):.4f})")
    print(f"Mean F1 Score: {np.mean(f1s):.4f} (+/- {np.std(f1s):.4f})")
    
    print(f"\nDetailed Results:")
    for r in fold_results:
        print(f"Fold {r['fold']}: Acc={r['accuracy']:.4f}, Prec={r['precision']:.4f}, Rec={r['recall']:.4f}, F1={r['f1']:.4f}")

if __name__ == "__main__":
    main()
