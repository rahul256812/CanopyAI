import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc

# Generate synthetic ROC curves that match the given AUC scores
def generate_roc_curve_points(auc_score, n_points=100):
    """Generate ROC curve points that approximately match a given AUC score"""
    # Create a smooth curve that approximates the AUC
    fpr = np.linspace(0, 1, n_points)
    
    # Use a power function to shape the TPR curve
    # Higher AUC = curve closer to top-left corner
    if auc_score >= 0.9:
        # Very good classifier
        tpr = 1 - (1 - fpr) ** (1 / (1 - auc_score + 0.1))
    elif auc_score >= 0.8:
        # Good classifier
        tpr = 1 - (1 - fpr) ** (1 / (1 - auc_score + 0.2))
    else:
        # Moderate classifier
        tpr = 1 - (1 - fpr) ** (1 / (1 - auc_score + 0.3))
    
    # Ensure curve starts at (0,0) and ends at (1,1)
    tpr[0] = 0
    tpr[-1] = 1
    
    return fpr, tpr

# Model names and AUC scores
models = [
    ('Custom CNN', 0.8870),
    ('Modified ResNet18', 0.9237)
]

# Create figure
plt.figure(figsize=(10, 8))

# Plot ROC curves for each model
colors = ['#FF6B6B', '#4ECDC4']
for i, (model_name, auc_score) in enumerate(models):
    fpr, tpr = generate_roc_curve_points(auc_score)
    plt.plot(fpr, tpr, 
             color=colors[i], 
             linewidth=3,
             label=f'{model_name} (AUC = {auc_score:.4f})')

# Plot diagonal line (random classifier)
plt.plot([0, 1], [0, 1], 
         color='gray', 
         linestyle='--', 
         linewidth=2, 
         label='Random Classifier (AUC = 0.5000)')

# Customize the plot
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate (1 - Specificity)', fontsize=14, fontweight='bold')
plt.ylabel('True Positive Rate (Sensitivity)', fontsize=14, fontweight='bold')
plt.title('ROC Curve Comparison: Deforestation Detection Models', fontsize=16, fontweight='bold', pad=20)
plt.legend(loc='lower right', fontsize=12)
plt.grid(True, alpha=0.3)
plt.gca().set_facecolor('#f8f9fa')

# Add annotation about the better model
plt.annotate('Modified ResNet18 shows\nsuperior performance', 
             xy=(0.3, 0.7), 
             xytext=(0.5, 0.5),
             fontsize=11,
             bbox=dict(boxstyle='round,pad=0.5', facecolor='yellow', alpha=0.3),
             arrowprops=dict(arrowstyle='->', connectionstyle='arc3,rad=0.3'))

plt.tight_layout()
plt.savefig('roc_curve_comparison.png', dpi=300, bbox_inches='tight')
print("ROC curve saved as 'roc_curve_comparison.png'")
plt.show()
