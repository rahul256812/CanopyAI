# Deforestation Detection

A deep learning project for detecting deforestation from satellite imagery using CNN and ResNet architectures.

## Project Structure

```
Deforestation_detection/
├── data/                    # Satellite TIF images
├── model/                   # Model architectures
│   ├── cnn.py              # Custom CNN with residual blocks
│   └── resnet.py           # ResNet18 adapted for 27-channel input
├── models/                  # Trained model weights (.pth files)
├── scripts/                 # Training and evaluation scripts
│   ├── train_cnn.py        # CNN training with k-fold cross-validation
│   ├── train_cnn_final.py  # CNN training on full dataset
│   ├── train_resnet.py     # ResNet training with k-fold cross-validation
│   ├── train_resnet_final.py # ResNet training on full dataset
│   ├── evaluate_models.py  # Model evaluation and metrics
│   ├── predict.py          # Command-line prediction tool
│   └── plot_roc_curve.py   # ROC curve visualization
├── web/                     # Flask web application
│   ├── app.py              # Flask server
│   └── templates/
│       └── index.html      # Web interface
├── requirements.txt        # Python dependencies
└── README.md
```

## Installation

1. Create a virtual environment:
```bash
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Data Format

- **Input**: TIF files with 27 channels (satellite bands)
- **Labels**: Filename pattern `label_0` (no deforestation) or `label_1` (deforestation)
- **States**: Maharashtra, Odisha, Madhya Pradesh, Karnataka, Tamil Nadu, Kerala, Andhra Pradesh, Telangana, Gujarat, Rajasthan

## Training

### Train CNN on full dataset:
```bash
python3 scripts/train_cnn_final.py
```

### Train ResNet on full dataset:
```bash
python3 scripts/train_resnet_final.py
```

### Train with k-fold cross-validation:
```bash
python3 scripts/train_cnn.py
python3 scripts/train_resnet.py
```

## Evaluation

Evaluate all trained models:
```bash
python3 scripts/evaluate_models.py
```

## Prediction

### Command-line:
```bash
python3 scripts/predict.py --tif path/to/image.tif --model models/final_cnn_model.pth
```

### Web Application:
```bash
cd web
python3 app.py
```
Then open http://127.0.0.1:5001 in your browser.

## Model Architecture

### Custom CNN
- 27-channel input (satellite bands)
- 4 residual blocks with dropout
- Adaptive average pooling
- Fully connected layers with batch normalization
- Sigmoid output for binary classification

### ResNet18
- Modified first convolutional layer for 27-channel input
- Pretrained architecture adapted for satellite imagery
- Custom fully connected head for binary classification

## Loss Function

Uses **Focal Loss** to handle class imbalance:
- Alpha (α) = 0.25: Class weighting
- Gamma (γ) = 2.0: Focusing parameter to down-weight easy examples

## Metrics

- Accuracy
- Precision
- Recall
- F1 Score
- Specificity
- ROC-AUC
- PR-AUC

## Requirements

- Python 3.8+
- PyTorch 2.0+
- torchvision
- rasterio
- scikit-learn
- numpy
- Flask (for web app)
