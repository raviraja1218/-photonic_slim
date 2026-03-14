"""
Test accuracy recovery with new 64-mode PINN
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tqdm import tqdm

from src.architectures.clements_mesh import ClementsMesh
from src.physics.thermal_crosstalk import ThermalCrosstalk
from src.physics.noise_models import NoisePipeline

# Phase 1 model (98.38%)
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

# PINN architecture
class PINN64(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(64, 256),
            nn.ReLU(),
            nn.Linear(256, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 64)
        )
        self.scale = nn.Parameter(torch.tensor(3.14159))
    
    def forward(self, x):
        return self.net(x/self.scale - 1) * self.scale + self.scale

def main():
    device = 'cuda'
    print("="*60)
    print("ACCURACY RECOVERY TEST - 98.38% MODEL")
    print("="*60)
    
    # Load models
    phase1 = Phase1Model98().to(device)
    phase1.load_state_dict(torch.load('results/phase1/phase1_98.pt'))
    phase1.eval()
    print("✅ Phase 1 model loaded")
    
    pinn = PINN64().to(device)
    pinn.load_state_dict(torch.load('results/phase2/pinn/pinn_64_new.pt'))
    pinn.eval()
    print("✅ PINN loaded")
    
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
        ("Baseline (No Noise)", False, False, False),
        ("Noise Only", False, True, True),
        ("PINN Compensated", True, True, True)
    ]
    
    results = {}
    for name, use_pinn, add_noise, use_noise in scenarios:
        print(f"\n📊 Testing: {name}")
        correct = 0
        total = 0
        
        with torch.no_grad():
            for data, target in tqdm(test_loader, desc=name):
                data, target = data.to(device), target.to(device)
                output = phase1(
                    data, 
                    use_pinn=use_pinn, 
                    pinn=pinn if use_pinn else None,
                    add_noise=add_noise, 
                    noise=noise if use_noise else None
                )
                _, predicted = output.max(1)
                total += target.size(0)
                correct += predicted.eq(target).sum().item()
        
        acc = 100. * correct / total
        results[name] = acc
        print(f"  Accuracy: {acc:.2f}%")
    
    # Results
    print("\n" + "="*60)
    print("FINAL RESULTS")
    print("="*60)
    baseline = results.get("Baseline (No Noise)", 0)
    noisy = results.get("Noise Only", 0)
    recovered = results.get("PINN Compensated", 0)
    
    print(f"Baseline      : {baseline:.2f}%")
    print(f"Noise Only    : {noisy:.2f}%")
    print(f"PINN          : {recovered:.2f}%")
    print(f"Recovery      : {recovered - noisy:.2f}%")
    
    # Save
    with open('results/phase2/pinn/Ph2_Accuracy_Recovery_98.csv', 'w') as f:
        f.write("scenario,accuracy\n")
        for name, acc in results.items():
            f.write(f"{name},{acc:.2f}\n")
    
    print("\n✅ Saved: results/phase2/pinn/Ph2_Accuracy_Recovery_98.csv")

if __name__ == "__main__":
    main()
