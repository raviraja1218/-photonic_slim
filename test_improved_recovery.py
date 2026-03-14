"""
Test improved PINN accuracy recovery
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tqdm import tqdm

from src.architectures.clements_mesh import ClementsMesh
from src.physics.thermal_crosstalk import ThermalCrosstalk
from src.physics.noise_models import NoisePipeline

# [Include model definitions from previous scripts]

def main():
    device = 'cuda'
    print("="*60)
    print("IMPROVED PINN RECOVERY TEST")
    print("="*60)
    
    # Load Phase 1 model
    phase1 = Phase1Model98().to(device)
    phase1.load_state_dict(torch.load('results/phase1/phase1_98.pt'))
    phase1.eval()
    
    # Load improved PINN
    pinn = ImprovedPINN().to(device)
    pinn.load_state_dict(torch.load('results/phase2/pinn/pinn_improved.pt'))
    pinn.eval()
    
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
    
    # Test
    scenarios = [
        ("Baseline", False, False),
        ("Noise Only", False, True),
        ("Improved PINN", True, True)
    ]
    
    results = {}
    for name, use_pinn, add_noise in scenarios:
        print(f"\n📊 Testing: {name}")
        correct = 0
        total = 0
        
        with torch.no_grad():
            for data, target in tqdm(test_loader, desc=name):
                data, target = data.to(device), target.to(device)
                
                if use_pinn:
                    x = phase1.downsample(data.view(data.size(0), -1))
                    x = pinn(x)
                    if add_noise:
                        x = noise(x)
                elif add_noise:
                    x = phase1.downsample(data.view(data.size(0), -1))
                    x = noise(x)
                else:
                    x = phase1.downsample(data.view(data.size(0), -1))
                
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
    print("FINAL RESULTS")
    print("="*60)
    baseline = results.get("Baseline", 0)
    noisy = results.get("Noise Only", 0)
    pinn_acc = results.get("Improved PINN", 0)
    
    print(f"Baseline        : {baseline:.2f}%")
    print(f"Noise Only      : {noisy:.2f}%")
    print(f"Improved PINN   : {pinn_acc:.2f}%")
    print(f"Recovery        : {pinn_acc - noisy:.2f}%")
    print(f"Target >95%     : {'✅' if pinn_acc > 95 else '❌'}")

if __name__ == "__main__":
    main()
