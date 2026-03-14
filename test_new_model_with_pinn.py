"""
Test new Phase 1 model with PINN compensation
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

# PINN architecture
class ProperPINN(nn.Module):
    def __init__(self, n_modes=32):  # Match hidden_dim=32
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

# Phase 1 model architecture (from retrain)
class SimpleOpticalNet(nn.Module):
    def __init__(self, hidden_dim=32):
        super().__init__()
        self.downsample = nn.Linear(784, hidden_dim, bias=False)
        self.optical_mesh = ClementsMesh(hidden_dim, trainable=False)
        self.classifier = nn.Linear(hidden_dim, 10)
    
    def forward(self, x):
        x = x.view(x.size(0), -1)
        x = self.downsample(x)
        x = x.to(torch.complex64)
        x = self.optical_mesh(x)
        x = torch.abs(x)**2
        x = x.float()
        return self.classifier(x)

class OpticalNetWithPINN(nn.Module):
    def __init__(self, phase1_model, pinn_path, hidden_dim=32):
        super().__init__()
        
        # Use the loaded Phase 1 model
        self.phase1 = phase1_model
        self.downsample = self.phase1.downsample
        self.optical_mesh = self.phase1.optical_mesh
        self.classifier = self.phase1.classifier
        
        # Load PINN
        self.pinn = ProperPINN(hidden_dim)
        self.pinn.load_state_dict(torch.load(pinn_path))
        self.pinn.eval()
        print("✅ PINN loaded")
        
        # Noise pipeline
        self.thermal = ThermalCrosstalk(hidden_dim)
        self.noise = NoisePipeline(self.thermal, n_bits=4, noise_std=0.05)
        
    def forward(self, x, use_pinn=True, add_noise=True):
        x = x.view(x.size(0), -1)
        x = self.downsample(x)
        
        if use_pinn:
            x = self.pinn(x)
        
        if add_noise:
            x = self.noise(x)
        
        x = x.to(torch.complex64)
        x = self.optical_mesh(x)
        x = torch.abs(x)**2
        x = x.float()
        
        return self.classifier(x)

def main():
    device = 'cuda'
    print("="*60)
    print("TESTING NEW MODEL WITH PINN")
    print("="*60)
    
    # Load Phase 1 model
    phase1_model = SimpleOpticalNet(hidden_dim=32)
    checkpoint = torch.load('results/phase1/test_model.pt', map_location='cpu')
    phase1_model.load_state_dict(checkpoint)
    phase1_model = phase1_model.to(device)
    phase1_model.eval()
    print("✅ Phase 1 model loaded")
    
    # Load test data
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    test_dataset = datasets.MNIST('./data', train=False, transform=transform)
    test_loader = DataLoader(test_dataset, batch_size=128, shuffle=False)
    
    # First verify Phase 1 accuracy
    print("\n🔍 Verifying Phase 1 model...")
    correct = 0
    total = 0
    with torch.no_grad():
        for data, target in tqdm(test_loader, desc="Testing Phase 1"):
            data, target = data.to(device), target.to(device)
            output = phase1_model(data)
            _, predicted = output.max(1)
            total += target.size(0)
            correct += predicted.eq(target).sum().item()
    
    phase1_acc = 100. * correct / total
    print(f"Phase 1 accuracy: {phase1_acc:.2f}%")
    
    # Test with PINN (if available)
    try:
        pinn_model = OpticalNetWithPINN(phase1_model, 'results/phase2/pinn/best_v3.pt').to(device)
        pinn_model.eval()
        
        # Test with noise
        print("\n📊 Testing with noise and PINN...")
        scenarios = [
            ("No Noise", False, False),
            ("Noise Only", True, False),
            ("With PINN", True, True)
        ]
        
        for name, add_noise, use_pinn in scenarios:
            correct = 0
            total = 0
            with torch.no_grad():
                for data, target in tqdm(test_loader, desc=name):
                    data, target = data.to(device), target.to(device)
                    output = pinn_model(data, use_pinn=use_pinn, add_noise=add_noise)
                    _, predicted = output.max(1)
                    total += target.size(0)
                    correct += predicted.eq(target).sum().item()
            
            acc = 100. * correct / total
            print(f"{name:12s}: {acc:.2f}%")
            
    except Exception as e:
        print(f"⚠️ PINN test skipped: {e}")

if __name__ == "__main__":
    main()
