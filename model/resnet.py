import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet18

class ResNet18_27Channels(nn.Module):
    def __init__(self, in_channels=27, num_classes=1):
        super().__init__()
        
        # Load pretrained ResNet18
        self.model = resnet18(pretrained=False)
        
        # Modify first convolutional layer to accept 27 channels instead of 3
        original_conv1 = self.model.conv1
        self.model.conv1 = nn.Conv2d(
            in_channels, 
            64, 
            kernel_size=7, 
            stride=2, 
            padding=3, 
            bias=False
        )
        
        # Initialize the new conv1 layer using kaiming initialization
        nn.init.kaiming_normal_(self.model.conv1.weight, mode='fan_out', nonlinearity='relu')
        
        # If in_channels == 3, we could copy weights from pretrained model
        # But for 27 channels, we'll train from scratch
        
        # Modify the final fully connected layer for binary classification
        self.model.fc = nn.Sequential(
            nn.Linear(self.model.fc.in_features, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        return self.model(x)


class FocalLoss(nn.Module):
    def __init__(self, alpha=0.25, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, inputs, targets):
        bce_loss = F.binary_cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-bce_loss)
        focal_loss = self.alpha * (1-pt)**self.gamma * bce_loss
        return focal_loss.mean()
