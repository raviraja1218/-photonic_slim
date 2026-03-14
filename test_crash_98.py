"""
Test accuracy crash with new 98.38% model
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tqdm import tqdm

from src.architectures.clements_mesh import ClementsMesh
from src.physics.thermal_crosstalk import ThermalCrosstalk
from src.physics.noise_models import NoisePipeline

# Phase 1 model architecture (matches new 98.38% model)
class Phase1Model98(nn.Module):
    def __init__(self, hidden_dim=64):
        super().__init__()
        self.downsample = nn.Linear(784, hidden_dim, bias=False)
        self.optical_mesh = ClementsMesh(hidden_dim, trainable=False)
        self.classifier = nn.Sequential(
            nn.ReLU(),
            nn.Linear(hidden_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 10)
        )
    
    def forward(self, x, add_noise=False, noise_pipeline=None):
        x = x.view(x.size(0), -1)
        x = self.downsample(x)
        
        if add_noise and noise_pipeline is not None:
            x = noise_pipeline(x)
        
        x = x.to(torch.complex64)
        x = self.optical_mesh(x)
        x = torch.abs(x)**2
        x = x.float()
        return self.classifier(x)

def main():
    device = 'cuda'
    print("="*60)
    print("TEST ACCURACY CRASH - 98.38% MODEL")
    print("="*60)
    
    # Load new model
    model = Phase1Model98(64).to(device)
    model.load_state_dict(torch.load('results/phase1/phase1_98.pt'))
    model.eval()
    print("✅ 98.38% model loaded")
    
    # Noise pipeline
    thermal = ThermalCrosstalk(64).to(device)
    noise = NoisePipeline(thermal, n_bits=4, noise_std=0.05).to(device)
    
    # Test data
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    test_dataset = datasets.MNIST('./data', train=False, transform=transform)
    test_loader = DataLoader(test_dataset, batch_size=128, shuffle=False)
    
    # Test without noise
    correct = 0
    total = 0
    with torch.no_grad():
        for data, target in tqdm(test_loader, desc="Baseline"):
            data, target = data.to(device), target.to(device)
            output = model(data)
            _, predicted = output.max(1)
            total += target.size(0)
            correct += predicted.eq(target).sum().item()
    
    baseline_acc = 100. * correct / total
    print(f"\n📊 Baseline accuracy: {baseline_acc:.2f}%")
    
    # Test with noise
    correct = 0
    total = 0
    with torch.no_grad():
        for data, target in tqdm(test_loader, desc="With Noise"):
            data, target = data.to(device), target.to(device)
            output = model(data, add_noise=True, noise_pipeline=noise)
            _, predicted = output.max(1)
            total += target.size(0)
            correct += predicted.eq(target).sum().item()
    
    noise_acc = 100. * correct / total
    print(f"📊 With noise: {noise_acc:.2f}%")
    print(f"📉 Drop: {baseline_acc - noise_acc:.2f}%")
    
    # Save results
    with open('results/phase2/noise/Ph2_Accuracy_Crash_98.txt', 'w') as f:
        f.write(f"Baseline accuracy: {baseline_acc:.2f}%\n")
        f.write(f"With noise: {noise_acc:.2f}%\n")
        f.write(f"Drop: {baseline_acc - noise_acc:.2f}%\n")
        f.write(f"Target <50%: {'✅ PASS' if noise_acc < 50 else '❌ FAIL'}\n")
    
    print("\n✅ Saved: results/phase2/noise/Ph2_Accuracy_Crash_98.txt")

if __name__ == "__main__":
    main()
