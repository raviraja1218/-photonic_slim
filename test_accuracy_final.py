"""
Final Accuracy Recovery Test
Uses real Phase 1 model (97.97%) and trained 64-mode PINN
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tqdm import tqdm
import numpy as np
import os
import glob

from src.architectures.clements_mesh import ClementsMesh
from src.physics.thermal_crosstalk import ThermalCrosstalk
from src.physics.noise_models import NoisePipeline

# PINN architecture (64-mode)
class PINN64(nn.Module):
    def __init__(self, n_modes=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_modes, 256),
            nn.ReLU(),
            nn.Linear(256, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, n_modes)
        )
        self.scale = nn.Parameter(torch.tensor(3.14159))
    
    def forward(self, x):
        return self.net(x/self.scale - 1) * self.scale + self.scale

# Exact Phase 1 model architecture
class Phase1Model(nn.Module):
    def __init__(self, hidden_dim=64):
        super().__init__()
        self.downsample = nn.Linear(784, hidden_dim, bias=False)
        self.optical_mesh = ClementsMesh(hidden_dim, trainable=False)
        self.classifier = nn.Sequential(
            nn.ReLU(),
            nn.Linear(hidden_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 10)
        )
    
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

def find_phase1_model():
    """Find the original Phase 1 model (97.97%)"""
    run_dirs = glob.glob('results/phase1/mnist/run_*')
    # Look for the specific run from Phase 1 report
    target_run = 'run_20260217_195134'
    for run_dir in run_dirs:
        if target_run in run_dir:
            model_path = os.path.join(run_dir, 'best_model.pt')
            if os.path.exists(model_path):
                return model_path
    # Fallback to latest
    latest_run = max(run_dirs, key=os.path.getctime)
    return os.path.join(latest_run, 'best_model.pt')

def main():
    device = 'cuda'
    print("="*60)
    print("FINAL ACCURACY RECOVERY TEST")
    print("="*60)
    
    # Find Phase 1 model
    phase1_path = find_phase1_model()
    print(f"Phase 1 model: {phase1_path}")
    
    # Load Phase 1 model
    phase1 = Phase1Model(64).to(device)
    checkpoint = torch.load(phase1_path, map_location='cpu')
    phase1.load_state_dict(checkpoint)
    phase1.eval()
    print("✅ Phase 1 model loaded")
    
    # Load PINN
    pinn = PINN64(64).to(device)
    pinn.load_state_dict(torch.load('results/phase2/pinn/pinn_64.pt'))
    pinn.eval()
    print("✅ PINN loaded")
    
    # Noise pipeline
    thermal = ThermalCrosstalk(64).to(device)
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
        ("1. Baseline (No Noise)", False, False),
        ("2. With Noise Only", True, False),
        ("3. PINN Compensated", True, True)
    ]
    
    results = {}
    
    for name, add_noise, use_pinn in scenarios:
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
                    noise_pipeline=noise if add_noise else None
                )
                
                _, predicted = output.max(1)
                total += target.size(0)
                correct += predicted.eq(target).sum().item()
        
        acc = 100. * correct / total
        results[name] = acc
        print(f"  Accuracy: {acc:.2f}%")
    
    # Print results
    print("\n" + "="*60)
    print("ACCURACY RECOVERY RESULTS")
    print("="*60)
    
    baseline = results.get("1. Baseline (No Noise)", 0)
    noisy = results.get("2. With Noise Only", 0)
    recovered = results.get("3. PINN Compensated", 0)
    
    print(f"Baseline (No Noise) : {baseline:.2f}%")
    print(f"Noise Only          : {noisy:.2f}%")
    print(f"PINN Compensated    : {recovered:.2f}%")
    print(f"Recovery            : {recovered - noisy:.2f}%")
    print(f"Recovery to Baseline: {100 * recovered/baseline:.1f}%")
    
    # Save results
    with open('results/phase2/pinn/Ph2_Accuracy_Recovery_Final.csv', 'w') as f:
        f.write("scenario,accuracy_percent\n")
        for name, acc in results.items():
            f.write(f"{name},{acc:.2f}\n")
    
    print("\n✅ Saved: results/phase2/pinn/Ph2_Accuracy_Recovery_Final.csv")

if __name__ == "__main__":
    main()
