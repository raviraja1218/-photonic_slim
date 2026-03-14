"""
Fixed Improved PINN Recovery Test
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tqdm import tqdm

from src.architectures.clements_mesh import ClementsMesh
from src.physics.thermal_crosstalk import ThermalCrosstalk
from src.physics.noise_models import NoisePipeline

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

# Basic PINN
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

# Improved PINN
class ImprovedPINN(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc1 = nn.Linear(64, 512)
        self.enc2 = nn.Linear(512, 1024)
        self.res1 = nn.Linear(1024, 1024)
        self.res2 = nn.Linear(1024, 1024)
        self.res3 = nn.Linear(1024, 1024)
        self.dec1 = nn.Linear(1024, 512)
        self.dec2 = nn.Linear(512, 256)
        self.dec3 = nn.Linear(256, 64)
        self.act = nn.ReLU()
        self.scale = nn.Parameter(torch.tensor(3.14159))
    
    def forward(self, x):
        x = x / self.scale - 1
        x = self.act(self.enc1(x))
        x = self.act(self.enc2(x))
        residual = x
        x = self.act(self.res1(x)) + residual
        residual = x
        x = self.act(self.res2(x)) + residual
        residual = x
        x = self.act(self.res3(x)) + residual
        x = self.act(self.dec1(x))
        x = self.act(self.dec2(x))
        x = self.dec3(x)
        return (x + 1) * self.scale

def main():
    device = 'cuda'
    print("="*60)
    print("IMPROVED PINN RECOVERY TEST - FIXED")
    print("="*60)
    
    # Load Phase 1 model
    phase1 = Phase1Model98().to(device)
    phase1.load_state_dict(torch.load('results/phase1/phase1_98.pt'))
    phase1.eval()
    print("✅ Phase 1 model loaded")
    
    # Load PINNs
    pinn_basic = PINN64().to(device)
    pinn_basic.load_state_dict(torch.load('results/phase2/pinn/pinn_64_new.pt'))
    pinn_basic.eval()
    print("✅ Basic PINN loaded")
    
    pinn_improved = ImprovedPINN().to(device)
    pinn_improved.load_state_dict(torch.load('results/phase2/pinn/pinn_improved.pt'))
    pinn_improved.eval()
    print("✅ Improved PINN loaded")
    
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
        ("Baseline (No Noise)", None, False),
        ("Noise Only", None, True),
        ("Basic PINN", pinn_basic, True),
        ("Improved PINN", pinn_improved, True)
    ]
    
    results = {}
    for name, pinn, add_noise in scenarios:
        print(f"\n📊 Testing: {name}")
        correct = 0
        total = 0
        
        with torch.no_grad():
            for data, target in tqdm(test_loader, desc=name):
                data, target = data.to(device), target.to(device)
                
                if name == "Baseline (No Noise)":
                    output = phase1(data)
                elif name == "Noise Only":
                    x = phase1.downsample(data.view(data.size(0), -1))
                    x = noise(x)
                    x = x.to(torch.complex64)
                    x = phase1.optical_mesh(x)
                    x = torch.abs(x)**2
                    x = x.float()
                    output = phase1.classifier(x)
                else:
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
    baseline = results.get("Baseline (No Noise)", 0)
    noisy = results.get("Noise Only", 0)
    basic = results.get("Basic PINN", 0)
    improved = results.get("Improved PINN", 0)
    
    print(f"Baseline (No Noise) : {baseline:.2f}%")
    print(f"Noise Only          : {noisy:.2f}%")
    print(f"Basic PINN          : {basic:.2f}%")
    print(f"Improved PINN       : {improved:.2f}%")
    print(f"Recovery (Basic)    : {basic - noisy:.2f}%")
    print(f"Recovery (Improved) : {improved - noisy:.2f}%")
    
    # Save results
    with open('results/phase2/pinn/Ph2_Recovery_Results.txt', 'w') as f:
        f.write(f"Baseline: {baseline:.2f}%\n")
        f.write(f"Noise Only: {noisy:.2f}%\n")
        f.write(f"Basic PINN: {basic:.2f}%\n")
        f.write(f"Improved PINN: {improved:.2f}%\n")
    
    print("\n✅ Results saved")

if __name__ == "__main__":
    main()
