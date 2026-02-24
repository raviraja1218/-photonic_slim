"""
Generate confusion matrix for best SLiM model
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from sklearn.metrics import confusion_matrix

from src.architectures.slim_working import WorkingSLiM

def main():
    device = 'cuda'
    print("="*60)
    print("CONFUSION MATRIX GENERATION")
    print("="*60)
    
    # Load best model
    model = WorkingSLiM(virtual_depth=100).to(device)
    model.load_state_dict(torch.load('results/phase3_slim/working_model.pt'))
    model.eval()
    
    # Data
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    test_dataset = datasets.MNIST('./data', train=False, transform=transform)
    test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)
    
    # Collect predictions
    all_preds = []
    all_targets = []
    
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            _, predicted = output.max(1)
            all_preds.extend(predicted.cpu().numpy())
            all_targets.extend(target.cpu().numpy())
    
    # Compute confusion matrix
    cm = confusion_matrix(all_targets, all_preds)
    
    # Plot
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=range(10), yticklabels=range(10))
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title(f'SLiM-100 Confusion Matrix (Accuracy: {np.trace(cm)/cm.sum()*100:.2f}%)')
    plt.tight_layout()
    plt.savefig('figures/phase3/Ph3_Confusion_Matrix.png', dpi=300)
    plt.savefig('figures/phase3/Ph3_Confusion_Matrix.pdf')
    print("✅ Saved: figures/phase3/Ph3_Confusion_Matrix.png")
    
    # Per-class accuracy
    class_acc = cm.diagonal() / cm.sum(axis=1)
    print("\nPer-class accuracy:")
    for i, acc in enumerate(class_acc):
        print(f"  Class {i}: {acc*100:.2f}%")

if __name__ == "__main__":
    main()
