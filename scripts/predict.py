import os
import sys
import torch
import torch.nn.functional as F
import rasterio
import argparse

# Add model directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'model'))
from cnn import ResearchCNN
from resnet import ResNet18_27Channels

def load_model(model_path, device):
    """Load the trained model"""
    # Determine model type based on filename
    if "cnn" in model_path.lower():
        model = ResearchCNN(in_channels=27).to(device)
    elif "resnet" in model_path.lower():
        model = ResNet18_27Channels(in_channels=27).to(device)
    else:
        raise ValueError("Model filename must contain 'cnn' or 'resnet' to determine model type")
    
    # Load weights
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    return model

def process_tif(tif_path):
    """Process TIF file for prediction"""
    with rasterio.open(tif_path) as src:
        img = src.read()
    
    img = torch.tensor(img, dtype=torch.float32)
    
    # Normalize to [0, 1]
    img_min = img.min()
    img_max = img.max()
    if img_max > img_min:
        img = (img - img_min) / (img_max - img_min)
    else:
        img = torch.zeros_like(img)
    
    # Resize to 64x64
    img = F.interpolate(img.unsqueeze(0), size=(64, 64), mode='bilinear', align_corners=False).squeeze(0)
    
    # Add batch dimension
    img = img.unsqueeze(0)
    
    return img

def predict_deforestation(tif_path, model_path, device):
    """Predict deforestation percentage for a TIF file"""
    # Load model
    model = load_model(model_path, device)
    
    # Process TIF file
    img = process_tif(tif_path)
    img = img.to(device)
    
    # Make prediction
    with torch.no_grad():
        output = model(img)
        probability = output.item()
    
    # Convert to percentage
    percentage = probability * 100
    
    return percentage

def main():
    parser = argparse.ArgumentParser(description='Predict deforestation percentage from TIF file')
    parser.add_argument('--tif', type=str, required=True, help='Path to TIF file')
    parser.add_argument('--model', type=str, default=os.path.join(os.path.dirname(__file__), '..', 'models', 'final_cnn_model.pth'), help='Path to model weights (.pth file)')
    parser.add_argument('--device', type=str, default='cpu', choices=['cpu', 'cuda'], help='Device to use')
    
    args = parser.parse_args()
    
    # Check if TIF file exists
    if not os.path.exists(args.tif):
        print(f"Error: TIF file not found: {args.tif}")
        return
    
    # Check if model file exists
    if not os.path.exists(args.model):
        print(f"Error: Model file not found: {args.model}")
        return
    
    # Set device
    device = torch.device(args.device if args.device == 'cuda' and torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Make prediction
    print(f"\nProcessing TIF file: {args.tif}")
    print(f"Using model: {args.model}")
    
    try:
        percentage = predict_deforestation(args.tif, args.model, device)
        print(f"\n{'='*50}")
        print(f"Deforestation Probability: {percentage:.2f}%")
        print(f"{'='*50}")
        
        # Add interpretation
        if percentage < 30:
            interpretation = "Low deforestation risk"
        elif percentage < 70:
            interpretation = "Moderate deforestation risk"
        else:
            interpretation = "High deforestation risk"
        
        print(f"Interpretation: {interpretation}")
        
    except Exception as e:
        print(f"Error during prediction: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
