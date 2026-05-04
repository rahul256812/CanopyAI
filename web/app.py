import os
import sys
import torch
import torch.nn.functional as F
import rasterio
from flask import Flask, render_template, request, jsonify
from werkzeug.utils import secure_filename
import tempfile

# Add model directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'model'))
from cnn import ResearchCNN
from resnet import ResNet18_27Channels

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 100 * 1024 * 1024  # 100MB max file size
app.config['UPLOAD_FOLDER'] = tempfile.gettempdir()
app.config['ALLOWED_EXTENSIONS'] = {'tif', 'tiff'}

# Load model on startup
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Default model path
MODEL_PATH = os.path.join(os.path.dirname(__file__), '..', 'models', 'final_cnn_model.pth')

def load_model(model_path, device):
    """Load the trained model"""
    if "cnn" in model_path.lower():
        model = ResearchCNN(in_channels=27).to(device)
    elif "resnet" in model_path.lower():
        model = ResNet18_27Channels(in_channels=27).to(device)
    else:
        raise ValueError("Model filename must contain 'cnn' or 'resnet' to determine model type")
    
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    return model

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in app.config['ALLOWED_EXTENSIONS']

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

def predict_deforestation(tif_path, model, device):
    """Predict deforestation percentage for a TIF file"""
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

# Load model at startup
try:
    model = load_model(MODEL_PATH, device)
    print(f"Model loaded successfully: {MODEL_PATH}")
except Exception as e:
    print(f"Error loading model: {e}")
    model = None

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400
    
    file = request.files['file']
    
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    
    if not allowed_file(file.filename):
        return jsonify({'error': 'Only TIF/TIFF files are allowed'}), 400
    
    if model is None:
        return jsonify({'error': 'Model not loaded. Check server logs.'}), 500
    
    try:
        # Save uploaded file temporarily
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        # Make prediction
        percentage = predict_deforestation(filepath, model, device)
        
        # Clean up
        os.remove(filepath)
        
        # Add interpretation
        if percentage < 30:
            interpretation = "Low deforestation risk"
            color = "green"
        elif percentage < 70:
            interpretation = "Moderate deforestation risk"
            color = "orange"
        else:
            interpretation = "High deforestation risk"
            color = "red"
        
        return jsonify({
            'success': True,
            'percentage': round(percentage, 2),
            'interpretation': interpretation,
            'color': color
        })
        
    except Exception as e:
        # Clean up on error
        if os.path.exists(filepath):
            os.remove(filepath)
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5001)
