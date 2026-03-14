"""
Test MNIST accuracy recovery with trained PINN
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import numpy as np
from tqdm import tqdm

from src.architectures.clements_mesh import ClementsMesh
from src.physics.thermal_crosstalk import ThermalCrosstalk
from src.physics.noise_models import NoisePipeline

# Define the PINN architecture (same as training)
class ProperPINN(nn.Module):
    def __init__(self, n_modes=64):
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

class OpticalNetWithPINN(nn.Module):
    """Optical network with PINN compensation"""
    def __init__(self, pinn_path, hidden_dim=64):
        super().__init__()
        self.downsample = nn.Linear(784, hidden_dim, bias=False)
        self.optical_mesh = ClementsMesh(hidden_dim, trainable=False)
        
        # Load PINN
        self.pinn = ProperPINN(hidden_dim)
        self.pinn.load_state_dict(torch.load(pinn_path))
        self.pinn.eval()
        
        # Noise pipeline
        thermal = ThermalCrosstalk(hidden_dim)
        self.noise = NoisePipeline(thermal, n_bits=4, noise_std=0.05)
        
        # Classifier (from Phase 1)
        self.classifier = nn.Sequential(
            nn.ReLU(),
            nn.Linear(hidden_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 10)
        )
        
    def forward(self, x, use_pinn=True):
        x = x.view(x.size(0), -1)
        x = self.downsample(x)
        
        if use_pinn:
            # Apply PINN compensation
            x = self.pinn(x)
        
        # Apply noise
        x = self.noise(x)
        
        # Optical processing
        x = x.to(torch.complex64)
        x = self.optical_mesh(x)
        x = torch.abs(x)**2
        x = x.float()
        
        return self.classifier(x)

def main():
    device = 'cuda'
    print("="*60)
    print("MNIST ACCURACY RECOVERY TEST")
    print("="*60)
    
    # Load test data
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    test_dataset = datasets.MNIST('./data', train=False, transform=transform)
    test_loader = DataLoader(test_dataset, batch_size=128, shuffle=False)
    
    # Test scenarios
    scenarios = [
        ("No Noise (Ideal)", False, False),
        ("Noise Only (No PINN)", True, False),
        ("With PINN Compensation", True, True)
    ]
    
    results = {}
    
    for scenario_name, add_noise, use_pinn in scenarios:
        print(f"\n📊 Testing: {scenario_name}")
        
        # Load Phase 1 model weights
        model = OpticalNetWithPINN('results/phase2/pinn/best_v3.pt').to(device)
        
        # Load Phase 1 pretrained weights (you need to adapt this)
        # This is simplified - you'll need to properly load your Phase 1 model
        
        correct = 0
        total = 0
        
        with torch.no_grad():
            for data, target in tqdm(test_loader, desc=scenario_name):
                data, target = data.to(device), target.to(device)
                
                # Forward pass
                if use_pinn:
                    output = model(data, use_pinn=True)
                elif add_noise:
                    output = model(data, use_pinn=False)
                else:
                    # Direct optical path without noise
                    x = data.view(data.size(0), -1)
                    x = model.downsample(x)
                    x = x.to(torch.complex64)
                    x = model.optical_mesh(x)
                    x = torch.abs(x)**2
                    x = x.float()
                    output = model.classifier(x)
                
                _, predicted = output.max(1)
                total += target.size(0)
                correct += predicted.eq(target).sum().item()
        
        accuracy = 100. * correct / total
        results[scenario_name] = accuracy
        print(f"  Accuracy: {accuracy:.2f}%")
    
    # Save results
    print("\n" + "="*60)
    print("ACCURACY RECOVERY RESULTS")
    print("="*60)
    for scenario, acc in results.items():
        print(f"{scenario:25s}: {acc:.2f}%")
    
    # Save to CSV
    import csv
    with open('results/phase2/pinn/Ph2_Accuracy_Recovery.csv', 'w') as f:
        writer = csv.writer(f)
        writer.writerow(['scenario', 'accuracy_percent'])
        for scenario, acc in results.items():
            writer.writerow([scenario, acc])
    
    print("\n✅ Saved: results/phase2/pinn/Ph2_Accuracy_Recovery.csv")

if __name__ == "__main__":
    main()
