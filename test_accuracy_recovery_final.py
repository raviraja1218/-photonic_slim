"""
Final MNIST accuracy recovery test - with correct Phase 1 architecture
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

# PINN architecture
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

# EXACT Phase 1 architecture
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
    
    def forward(self, x):
        x = x.view(x.size(0), -1)
        x = self.downsample(x)
        x = x.to(torch.complex64)
        x = self.optical_mesh(x)
        x = torch.abs(x)**2
        x = x.float()
        return self.classifier(x)

class OpticalNetWithPINN(nn.Module):
    def __init__(self, phase1_model_path, pinn_path, hidden_dim=64):
        super().__init__()
        
        # Load Phase 1 model directly
        self.phase1 = Phase1Model(hidden_dim)
        checkpoint = torch.load(phase1_model_path, map_location='cpu')
        
        # Handle different checkpoint formats
        if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            self.phase1.load_state_dict(checkpoint['model_state_dict'])
        elif isinstance(checkpoint, dict):
            self.phase1.load_state_dict(checkpoint)
        else:
            self.phase1.load_state_dict(checkpoint)
        
        self.phase1.eval()
        print("✅ Phase 1 model loaded successfully")
        
        # Extract components
        self.downsample = self.phase1.downsample
        self.optical_mesh = self.phase1.optical_mesh
        self.classifier = self.phase1.classifier
        
        # Load PINN
        self.pinn = ProperPINN(hidden_dim)
        self.pinn.load_state_dict(torch.load(pinn_path))
        self.pinn.eval()
        print("✅ PINN weights loaded")
        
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

def test_phase1_directly(phase1_path, test_loader, device):
    """Test Phase 1 model directly to verify it works"""
    model = Phase1Model(64).to(device)
    checkpoint = torch.load(phase1_path, map_location='cpu')
    
    if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    elif isinstance(checkpoint, dict):
        model.load_state_dict(checkpoint)
    else:
        model.load_state_dict(checkpoint)
    
    model.eval()
    
    correct = 0
    total = 0
    with torch.no_grad():
        for data, target in tqdm(test_loader, desc="Testing Phase 1"):
            data, target = data.to(device), target.to(device)
            output = model(data)
            _, predicted = output.max(1)
            total += target.size(0)
            correct += predicted.eq(target).sum().item()
    
    return 100. * correct / total

def main():
    device = 'cuda'
    print("="*60)
    print("MNIST ACCURACY RECOVERY TEST - FINAL")
    print("="*60)
    
    # Find Phase 1 model
    run_dirs = glob.glob('results/phase1/mnist/run_*')
    latest_run = max(run_dirs, key=os.path.getctime)
    phase1_path = os.path.join(latest_run, 'best_model.pt')
    
    print(f"Phase 1 model: {phase1_path}")
    
    # Load test data
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    test_dataset = datasets.MNIST('./data', train=False, transform=transform)
    test_loader = DataLoader(test_dataset, batch_size=128, shuffle=False)
    
    # First verify Phase 1 works
    print("\n🔍 Verifying Phase 1 model...")
    phase1_acc = test_phase1_directly(phase1_path, test_loader, device)
    print(f"Phase 1 accuracy: {phase1_acc:.2f}%")
    
    if phase1_acc < 90:
        print("⚠️  Warning: Phase 1 accuracy is low - check model loading")
    
    # Test scenarios
    scenarios = [
        ("Ideal (No Noise)", False, False),
        ("Noise Only", True, False),
        ("PINN Compensated", True, True)
    ]
    
    results = {}
    
    for scenario_name, add_noise, use_pinn in scenarios:
        print(f"\n📊 Testing: {scenario_name}")
        
        model = OpticalNetWithPINN(phase1_path, 'results/phase2/pinn/best_v3.pt').to(device)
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
    
    ideal = results.get("Ideal (No Noise)", 0)
    noisy = results.get("Noise Only", 0)
    pinn = results.get("PINN Compensated", 0)
    
    print(f"Phase 1 (Reference) : {phase1_acc:.2f}%")
    print(f"Ideal (No Noise)    : {ideal:.2f}%")
    print(f"Noise Only          : {noisy:.2f}%")
    print(f"PINN Compensated    : {pinn:.2f}%")
    print(f"Recovery            : {pinn - noisy:.2f}%")
    print(f"Recovery to Ideal   : {100 * pinn/phase1_acc:.1f}%")
    
    # Save results
    import csv
    with open('results/phase2/pinn/Ph2_Accuracy_Recovery.csv', 'w') as f:
        writer = csv.writer(f)
        writer.writerow(['scenario', 'accuracy_percent'])
        writer.writerow(['Phase1_Reference', phase1_acc])
        for scenario, acc in results.items():
            writer.writerow([scenario, acc])
    
    print("\n✅ Saved: results/phase2/pinn/Ph2_Accuracy_Recovery.csv")

if __name__ == "__main__":
    main()
