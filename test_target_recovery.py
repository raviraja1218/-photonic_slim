"""
Test target PINN accuracy recovery
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tqdm import tqdm
import numpy as np

from src.architectures.clements_mesh import ClementsMesh
from src.physics.thermal_crosstalk import ThermalCrosstalk
from src.physics.noise_models import NoisePipeline
from src.pinn.target_pinn import TargetPINN

# Phase 1 Model (98.38%)
class Phase1Model98(nn.Module):
    def __init__(self):
        super().__init__()
        self.downsample = nn.Linear(784, 64, bias=False)
        self.optical_mesh = ClementsMesh(64, trainable=False)
        self.classifier = nn.Sequential(
            nn.ReLU(),
            nn.Linear(64, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 10)
        )
    
    def forward(self, x, use_pinn=False, pinn=None, add_noise=False, noise=None):
        x = x.view(x.size(0), -1)
        x = self.downsample(x)
        
        if use_pinn and pinn is not None:
            x = pinn(x)
        
        if add_noise and noise is not None:
            x = noise(x)
        
        x = x.to(torch.complex64)
        x = self.optical_mesh(x)
        x = torch.abs(x)**2
        x = x.float()
        return self.classifier(x)

def main():
    device = 'cuda'
    print("="*60)
    print("TARGET PINN ACCURACY RECOVERY TEST")
    print("="*60)
    
    # Load models
    phase1 = Phase1Model98().to(device)
    phase1.load_state_dict(torch.load('results/phase1/phase1_98.pt'))
    phase1.eval()
    print("✅ Phase 1 model loaded")
    
    pinn = TargetPINN(64).to(device)
    pinn.load_state_dict(torch.load('results/phase2/pinn/target_best.pt'))
    pinn.eval()
    print("✅ Target PINN loaded")
    
    # Noise
    thermal = ThermalCrosstalk(64).to(device)
    noise = NoisePipeline(thermal, n_bits=4, noise_std=0.05).to(device)
    
    # Test data
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    test_dataset = datasets.MNIST('./data', train=False, transform=transform)
    test_loader = DataLoader(test_dataset, batch_size=128, shuffle=False)
    
    # Test scenarios
    scenarios = [
        ("Baseline", False, False),
        ("Noise Only", False, True),
        ("Target PINN", True, True)
    ]
    
    results = {}
    for name, use_pinn, add_noise in scenarios:
        print(f"\n📊 Testing: {name}")
        correct = 0
        total = 0
        
        with torch.no_grad():
            for data, target in tqdm(test_loader, desc=name):
                data, target = data.to(device), target.to(device)
                
                if name == "Baseline":
                    output = phase1(data)
                elif name == "Noise Only":
                    x = phase1.downsample(data.view(data.size(0), -1))
                    x = noise(x)
                    x = x.to(torch.complex64)
                    x = phase1.optical_mesh(x)
                    x = torch.abs(x)**2
                    x = x.float()
                    output = phase1.classifier(x)
                else:  # Target PINN
                    x = phase1.downsample(data.view(data.size(0), -1))
                    x = pinn(x)
                    x = noise(x)
                    x = x.to(torch.complex64)
                    x = phase1.optical_mesh(x)
                    x = torch.abs(x)**2
                    x = x.float()
                    output = phase1.classifier(x)
                
                _, predicted = output.max(1)
                total += target.size(0)
                correct += predicted.eq(target).sum().item()
        
        acc = 100. * correct / total
        results[name] = acc
        print(f"  Accuracy: {acc:.2f}%")
    
    # Results
    print("\n" + "="*60)
    print("FINAL ACCURACY RECOVERY RESULTS")
    print("="*60)
    baseline = results.get("Baseline", 0)
    noisy = results.get("Noise Only", 0)
    pinn_acc = results.get("Target PINN", 0)
    
    print(f"Baseline      : {baseline:.2f}%")
    print(f"Noise Only    : {noisy:.2f}%")
    print(f"Target PINN   : {pinn_acc:.2f}%")
    print(f"Recovery      : {pinn_acc - noisy:.2f}%")
    print(f"Target >95%   : {'✅' if pinn_acc > 95 else '❌'}")

if __name__ == "__main__":
    main()
