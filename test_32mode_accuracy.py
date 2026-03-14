"""
Test accuracy recovery with working 32-mode model
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tqdm import tqdm

from src.architectures.clements_mesh import ClementsMesh
from src.physics.thermal_crosstalk import ThermalCrosstalk
from src.physics.noise_models import NoisePipeline

# PINN architecture (32-mode)
class PINN32(nn.Module):
    def __init__(self, n_modes=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_modes, 128),
            nn.ReLU(),
            nn.Linear(128, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, n_modes)
        )
        self.scale = nn.Parameter(torch.tensor(3.14159))
    
    def forward(self, x):
        return self.net(x/self.scale - 1) * self.scale + self.scale

# Phase 1 model (32-mode)
class Phase1Model32(nn.Module):
    def __init__(self, hidden_dim=32):
        super().__init__()
        self.downsample = nn.Linear(784, hidden_dim, bias=False)
        self.optical_mesh = ClementsMesh(hidden_dim, trainable=False)
        self.classifier = nn.Linear(hidden_dim, 10)
    
    def forward(self, x, use_pinn=False, pinn=None, add_noise=False, noise_pipeline=None):
        x = x.view(x.size(0), -1)
        x = self.downsample(x)
        
        if use_pinn and pinn is not None:
            x = pinn(x)
        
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
    print("32-MODE ACCURACY RECOVERY TEST")
    print("="*60)
    
    # Load Phase 1 model (32-mode)
    phase1 = Phase1Model32(32).to(device)
    phase1.load_state_dict(torch.load('results/phase1/test_model.pt'))
    phase1.eval()
    print("✅ 32-mode Phase 1 model loaded")
    
    # Load PINN (32-mode)
    pinn = PINN32(32).to(device)
    pinn.load_state_dict(torch.load('results/phase2/pinn/pinn_32.pt'))
    pinn.eval()
    print("✅ 32-mode PINN loaded")
    
    # Noise pipeline
    thermal = ThermalCrosstalk(32).to(device)
    noise = NoisePipeline(thermal, n_bits=4, noise_std=0.05).to(device)
    
    # Load test data
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    test_dataset = datasets.MNIST('./data', train=False, transform=transform)
    test_loader = DataLoader(test_dataset, batch_size=128, shuffle=False)
    
    # Test scenarios
    scenarios = [
        ("Baseline (No Noise)", False, False),
        ("Noise Only", True, False),
        ("PINN Compensated", True, True)
    ]
    
    results = {}
    for name, add_noise, use_pinn in scenarios:
        print(f"\n📊 Testing: {name}")
        correct = 0
        total = 0
        
        with torch.no_grad():
            for data, target in tqdm(test_loader, desc=name):
                data, target = data.to(device), target.to(device)
                output = phase1(data, use_pinn, pinn if use_pinn else None, add_noise, noise if add_noise else None)
                _, predicted = output.max(1)
                total += target.size(0)
                correct += predicted.eq(target).sum().item()
        
        acc = 100. * correct / total
        results[name] = acc
        print(f"  Accuracy: {acc:.2f}%")
    
    # Results
    print("\n" + "="*60)
    print("RESULTS")
    print("="*60)
    baseline = results.get("Baseline (No Noise)", 0)
    noisy = results.get("Noise Only", 0)
    pinn_acc = results.get("PINN Compensated", 0)
    
    print(f"Baseline      : {baseline:.2f}%")
    print(f"Noise Only    : {noisy:.2f}%")
    print(f"PINN          : {pinn_acc:.2f}%")
    print(f"Recovery      : {pinn_acc - noisy:.2f}%")

if __name__ == "__main__":
    main()
