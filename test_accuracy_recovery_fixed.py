"""
Fixed MNIST accuracy recovery test with proper Phase 1 weights
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import numpy as np
from tqdm import tqdm
import os
import glob

from src.architectures.clements_mesh import ClementsMesh
from src.physics.thermal_crosstalk import ThermalCrosstalk
from src.physics.noise_models import NoisePipeline

# Define the PINN architecture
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
    def __init__(self, phase1_model_path, pinn_path, hidden_dim=64):
        super().__init__()
        self.hidden_dim = hidden_dim
        
        # Load Phase 1 model weights
        print(f"Loading Phase 1 model from: {phase1_model_path}")
        phase1_checkpoint = torch.load(phase1_model_path, map_location='cpu')
        
        # Initialize components
        self.downsample = nn.Linear(784, hidden_dim, bias=False)
        self.optical_mesh = ClementsMesh(hidden_dim, trainable=False)
        self.classifier = nn.Sequential(
            nn.ReLU(),
            nn.Linear(hidden_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 10)
        )
        
        # Load Phase 1 weights
        # Note: You need to match the state dict keys
        phase1_state = {}
        for key, value in phase1_checkpoint.items():
            if 'downsample' in key:
                phase1_state[key] = value
            elif 'classifier' in key:
                phase1_state[key] = value
        
        self.load_state_dict(phase1_state, strict=False)
        print("✅ Phase 1 weights loaded")
        
        # Load PINN
        self.pinn = ProperPINN(hidden_dim)
        self.pinn.load_state_dict(torch.load(pinn_path))
        self.pinn.eval()
        print("✅ PINN weights loaded")
        
        # Noise pipeline
        thermal = ThermalCrosstalk(hidden_dim)
        self.noise = NoisePipeline(thermal, n_bits=4, noise_std=0.05)
        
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

def find_phase1_model():
    """Find the latest Phase 1 model"""
    run_dirs = glob.glob('results/phase1/mnist/run_*')
    if not run_dirs:
        return None
    latest_run = max(run_dirs, key=os.path.getctime)
    model_path = os.path.join(latest_run, 'best_model.pt')
    return model_path

def main():
    device = 'cuda'
    print("="*60)
    print("MNIST ACCURACY RECOVERY TEST - FIXED")
    print("="*60)
    
    # Find Phase 1 model
    phase1_path = find_phase1_model()
    if not phase1_path:
        print("❌ No Phase 1 model found!")
        return
    
    print(f"Found Phase 1 model: {phase1_path}")
    
    # Load test data
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    test_dataset = datasets.MNIST('./data', train=False, transform=transform)
    test_loader = DataLoader(test_dataset, batch_size=128, shuffle=False)
    
    # Test scenarios
    scenarios = [
        ("Ideal (No Noise)", False, False),
        ("Noise Only", True, False),
        ("PINN Compensated", True, True)
    ]
    
    results = {}
    
    for scenario_name, add_noise, use_pinn in scenarios:
        print(f"\n📊 Testing: {scenario_name}")
        
        # Create model
        model = OpticalNetWithPINN(
            phase1_path, 
            'results/phase2/pinn/best_v3.pt'
        ).to(device)
        model.eval()
        
        correct = 0
        total = 0
        
        with torch.no_grad():
            for data, target in tqdm(test_loader, desc=scenario_name):
                data, target = data.to(device), target.to(device)
                output = model(data, use_pinn=use_pinn, add_noise=add_noise)
                _, predicted = output.max(1)
                total += target.size(0)
                correct += predicted.eq(target).sum().item()
        
        accuracy = 100. * correct / total
        results[scenario_name] = accuracy
        print(f"  Accuracy: {accuracy:.2f}%")
    
    # Print results
    print("\n" + "="*60)
    print("ACCURACY RECOVERY RESULTS")
    print("="*60)
    baseline = results.get("Ideal (No Noise)", 0)
    noisy = results.get("Noise Only", 0)
    pinn = results.get("PINN Compensated", 0)
    
    print(f"Ideal (No Noise)    : {baseline:.2f}%")
    print(f"Noise Only          : {noisy:.2f}%")
    print(f"PINN Compensated    : {pinn:.2f}%")
    print(f"Recovery            : {pinn - noisy:.2f}%")
    print(f"Recovery to Ideal   : {100 * pinn/baseline:.1f}%")
    
    # Save results
    import csv
    with open('results/phase2/pinn/Ph2_Accuracy_Recovery.csv', 'w') as f:
        writer = csv.writer(f)
        writer.writerow(['scenario', 'accuracy_percent'])
        for scenario, acc in results.items():
            writer.writerow([scenario, acc])
    
    print("\n✅ Saved: results/phase2/pinn/Ph2_Accuracy_Recovery.csv")

if __name__ == "__main__":
    main()
