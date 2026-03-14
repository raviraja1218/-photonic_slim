"""
Demonstrate accuracy crash from 97.97% to <50% with noise
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import numpy as np
from src.architectures.clements_mesh import ClementsMesh
from src.physics.thermal_crosstalk import ThermalCrosstalk
from src.physics.noise_models import NoisePipeline

# Find latest Phase 1 model
import os
import glob

class OpticalNetWithNoise(nn.Module):
    """Optical network with noise injection"""
    def __init__(self, pretrained_path, hidden_dim=64):
        super().__init__()
        self.downsample = nn.Linear(784, hidden_dim, bias=False)
        self.optical_mesh = ClementsMesh(hidden_dim, trainable=False)
        self.classifier = nn.Sequential(
            nn.ReLU(),
            nn.Linear(hidden_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 10)
        )
        
        # Load pretrained weights
        checkpoint = torch.load(pretrained_path, map_location='cpu')
        self.load_state_dict(checkpoint, strict=False)
        
        # Add noise pipeline
        thermal = ThermalCrosstalk(n_modes=hidden_dim)
        self.noise_pipeline = NoisePipeline(thermal, n_bits=4, noise_std=0.05)
    
    def forward(self, x, add_noise=True):
        x = x.view(x.size(0), -1)
        x = self.downsample(x)
        
        if add_noise:
            # Apply noise to phases
            x = self.noise_pipeline(x)
        
        x = x.to(torch.complex64)
        x = self.optical_mesh(x)
        x = torch.abs(x)**2
        x = x.float()
        return self.classifier(x)

def evaluate(model, loader, device, add_noise=True):
    """Evaluate model accuracy"""
    model.eval()
    correct = 0
    total = 0
    
    with torch.no_grad():
        for data, target in loader:
            data, target = data.to(device), target.to(device)
            output = model(data, add_noise=add_noise)
            _, predicted = output.max(1)
            total += target.size(0)
            correct += predicted.eq(target).sum().item()
    
    return 100. * correct / total

def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # Find latest Phase 1 model
    run_dirs = glob.glob('results/phase1/mnist/run_*')
    latest_run = max(run_dirs, key=os.path.getctime)
    model_path = os.path.join(latest_run, 'best_model.pt')
    
    print("="*60)
    print("ACCURACY CRASH DEMONSTRATION")
    print("="*60)
    print(f"Loading model from: {model_path}")
    
    # Load test data
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    test_dataset = datasets.MNIST('./data', train=False, transform=transform)
    test_loader = DataLoader(test_dataset, batch_size=128, shuffle=False)
    
    # Create model with noise
    model = OpticalNetWithNoise(model_path).to(device)
    
    # Evaluate without noise (baseline)
    acc_clean = evaluate(model, test_loader, device, add_noise=False)
    print(f"\n📊 Baseline accuracy (no noise): {acc_clean:.2f}%")
    
    # Evaluate with noise
    acc_noisy = evaluate(model, test_loader, device, add_noise=True)
    print(f"📊 Accuracy with noise: {acc_noisy:.2f}%")
    
    # Calculate drop
    drop = acc_clean - acc_noisy
    print(f"\n📉 Accuracy drop: {drop:.2f}%")
    
    # Save results
    with open('results/phase2/noise/Ph2_Accuracy_Crash_Log.txt', 'w') as f:
        f.write("ACCURACY CRASH DEMONSTRATION\n")
        f.write("="*40 + "\n")
        f.write(f"Baseline accuracy (no noise): {acc_clean:.2f}%\n")
        f.write(f"Accuracy with noise: {acc_noisy:.2f}%\n")
        f.write(f"Accuracy drop: {drop:.2f}%\n")
        f.write(f"Target: <50% - {'✅ PASS' if acc_noisy < 50 else '❌ FAIL'}\n")
    
    print(f"\n✅ Results saved: results/phase2/noise/Ph2_Accuracy_Crash_Log.txt")
    
    # Generate confusion matrix for noisy case
    from sklearn.metrics import confusion_matrix
    import seaborn as sns
    import matplotlib.pyplot as plt
    
    model.eval()
    all_preds = []
    all_targets = []
    
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data, add_noise=True)
            _, predicted = output.max(1)
            all_preds.extend(predicted.cpu().numpy())
            all_targets.extend(target.cpu().numpy())
    
    cm = confusion_matrix(all_targets, all_preds)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Reds')
    plt.title(f'Confusion Matrix with Noise (Accuracy: {acc_noisy:.2f}%)')
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.tight_layout()
    plt.savefig('figures/phase2/Ph2_Noise_Impact_Confusion.png', dpi=300)
    print("✅ Saved: figures/phase2/Ph2_Noise_Impact_Confusion.png")

if __name__ == "__main__":
    main()
