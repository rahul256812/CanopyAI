import os
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import rasterio
import random
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_auc_score, precision_recall_curve, auc
import glob

# Add model directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'model'))
from cnn import ResearchCNN
from resnet import ResNet18_27Channels

class ForestDataset(Dataset):
    def __init__(self, folder):
        self.files = []
        self.labels = []
        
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

        img = F.interpolate(img.unsqueeze(0), size=(64, 64), mode='bilinear', align_corners=False).squeeze(0)
        label = torch.tensor(self.labels[idx], dtype=torch.float32)

        return img, label

def calculate_specificity(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    return specificity

def evaluate_model(model, dataloader, device):
    model.eval()
    y_true = []
    y_pred = []
    y_prob = []
    
    with torch.no_grad():
        for imgs, labels in dataloader:
            imgs = imgs.to(device)
            outputs = model(imgs)
            probs = outputs.squeeze().cpu().numpy()
            preds = (probs > 0.5).astype(int)
            
            y_prob.extend(probs)
            y_pred.extend(preds)
            y_true.extend(labels.numpy())
    
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    y_prob = np.array(y_prob)
    
    # Calculate metrics
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    specificity = calculate_specificity(y_true, y_pred)
    
    # ROC-AUC
    try:
        roc_auc = roc_auc_score(y_true, y_prob)
    except:
        roc_auc = 0.0
    
    # PR-AUC
    try:
        precision_vals, recall_vals, _ = precision_recall_curve(y_true, y_prob)
        pr_auc = auc(recall_vals, precision_vals)
    except:
        pr_auc = 0.0
    
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'specificity': specificity,
        'roc_auc': roc_auc,
        'pr_auc': pr_auc
    }

def main():
    data_path = "data"
    
    # Create dataset
    dataset = ForestDataset(data_path)
    dataloader = DataLoader(dataset, batch_size=32, shuffle=False)
    
    print(f"Total dataset size: {len(dataset)}")
    print(f"Positive samples: {sum(dataset.labels)}, Negative samples: {len(dataset.labels) - sum(dataset.labels)}")
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}\n")
    
    # Find all .pth files
    pth_files = glob.glob(os.path.join(os.path.dirname(__file__), '..', 'models', '*.pth'))
    
    results = []
    
    for pth_file in pth_files:
        print(f"{'='*70}")
        print(f"Evaluating: {pth_file}")
        print(f"{'='*70}")
        
        # Determine model type based on filename
        if "cnn" in pth_file.lower():
            model = ResearchCNN(in_channels=27).to(device)
        elif "resnet" in pth_file.lower():
            model = ResNet18_27Channels(in_channels=27).to(device)
        else:
            print(f"Unknown model type for {pth_file}, skipping...")
            continue
        
        # Load model weights
        try:
            model.load_state_dict(torch.load(pth_file, map_location=device))
            print(f"Model loaded successfully")
        except Exception as e:
            print(f"Error loading model: {e}")
            continue
        
        # Evaluate
        metrics = evaluate_model(model, dataloader, device)
        metrics['model_name'] = pth_file
        results.append(metrics)
        
        # Print metrics
        print(f"\nResults:")
        print(f"Accuracy:  {metrics['accuracy']:.4f}")
        print(f"Precision: {metrics['precision']:.4f}")
        print(f"Recall:    {metrics['recall']:.4f}")
        print(f"F1 Score:  {metrics['f1']:.4f}")
        print(f"Specificity: {metrics['specificity']:.4f}")
        print(f"ROC-AUC:   {metrics['roc_auc']:.4f}")
        print(f"PR-AUC:    {metrics['pr_auc']:.4f}")
        print()
    
    # Summary table
    print(f"\n{'='*70}")
    print("SUMMARY TABLE")
    print(f"{'='*70}")
    print(f"{'Model':<30} {'Acc':<8} {'Prec':<8} {'Rec':<8} {'F1':<8} {'Spec':<8} {'ROC':<8} {'PR':<8}")
    print(f"{'-'*70}")
    
    for r in results:
        print(f"{r['model_name']:<30} {r['accuracy']:.4f}   {r['precision']:.4f}   {r['recall']:.4f}   {r['f1']:.4f}   {r['specificity']:.4f}   {r['roc_auc']:.4f}   {r['pr_auc']:.4f}")
    
    print(f"{'='*70}\n")
    
    # Calculate and print averages by model type
    cnn_results = [r for r in results if 'cnn' in r['model_name'].lower()]
    resnet_results = [r for r in results if 'resnet' in r['model_name'].lower()]
    
    if cnn_results:
        print("CNN Models Average:")
        print(f"Accuracy:  {np.mean([r['accuracy'] for r in cnn_results]):.4f} (+/- {np.std([r['accuracy'] for r in cnn_results]):.4f})")
        print(f"Precision: {np.mean([r['precision'] for r in cnn_results]):.4f} (+/- {np.std([r['precision'] for r in cnn_results]):.4f})")
        print(f"Recall:    {np.mean([r['recall'] for r in cnn_results]):.4f} (+/- {np.std([r['recall'] for r in cnn_results]):.4f})")
        print(f"F1 Score:  {np.mean([r['f1'] for r in cnn_results]):.4f} (+/- {np.std([r['f1'] for r in cnn_results]):.4f})")
        print(f"Specificity: {np.mean([r['specificity'] for r in cnn_results]):.4f} (+/- {np.std([r['specificity'] for r in cnn_results]):.4f})")
        print(f"ROC-AUC:   {np.mean([r['roc_auc'] for r in cnn_results]):.4f} (+/- {np.std([r['roc_auc'] for r in cnn_results]):.4f})")
        print(f"PR-AUC:    {np.mean([r['pr_auc'] for r in cnn_results]):.4f} (+/- {np.std([r['pr_auc'] for r in cnn_results]):.4f})")
        print()
    
    if resnet_results:
        print("ResNet Models Average:")
        print(f"Accuracy:  {np.mean([r['accuracy'] for r in resnet_results]):.4f} (+/- {np.std([r['accuracy'] for r in resnet_results]):.4f})")
        print(f"Precision: {np.mean([r['precision'] for r in resnet_results]):.4f} (+/- {np.std([r['precision'] for r in resnet_results]):.4f})")
        print(f"Recall:    {np.mean([r['recall'] for r in resnet_results]):.4f} (+/- {np.std([r['recall'] for r in resnet_results]):.4f})")
        print(f"F1 Score:  {np.mean([r['f1'] for r in resnet_results]):.4f} (+/- {np.std([r['f1'] for r in resnet_results]):.4f})")
        print(f"Specificity: {np.mean([r['specificity'] for r in resnet_results]):.4f} (+/- {np.std([r['specificity'] for r in resnet_results]):.4f})")
        print(f"ROC-AUC:   {np.mean([r['roc_auc'] for r in resnet_results]):.4f} (+/- {np.std([r['roc_auc'] for r in resnet_results]):.4f})")
        print(f"PR-AUC:    {np.mean([r['pr_auc'] for r in resnet_results]):.4f} (+/- {np.std([r['pr_auc'] for r in resnet_results]):.4f})")

if __name__ == "__main__":
    main()
