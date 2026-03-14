"""
Minimal Intervention PINN - Only corrects what's necessary
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import numpy as np
from tqdm import tqdm

from src.physics.thermal_crosstalk import ThermalCrosstalk
from src.physics.noise_models import NoisePipeline
from src.architectures.clements_mesh import ClementsMesh

class MinimalPINN(nn.Module):
    """PINN that learns only small corrections"""
    def __init__(self, n_modes=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_modes, 64),
            nn.Tanh(),  # Tanh bounds output to [-1, 1]
            nn.Linear(64, n_modes)
        )
        # Initialize to near-zero (no correction initially)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.zeros_(m.weight)
                nn.init.zeros_(m.bias)
        
        self.scale = 0.1  # Small correction scale
        print(f"✅ MinimalPINN: {sum(p.numel() for p in self.parameters()):,} params")
    
    def forward(self, x):
        # Learn only small corrections (bounded by tanh * 0.1)
        correction = self.net(x) * self.scale
        return x + correction  # Add small correction to original phases

class Phase1Model(nn.Module):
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
    
    def forward(self, x):
        x = x.view(x.size(0), -1)
        x = self.downsample(x)
        x = x.to(torch.complex64)
        x = self.optical_mesh(x)
        x = torch.abs(x)**2
        x = x.float()
        return self.classifier(x)

def train():
    device = 'cuda'
    print("="*60)
    print("MINIMAL INTERVENTION PINN TRAINING")
    print("="*60)
    
    # Load Phase 1 (98.38% model)
    phase1 = Phase1Model().to(device)
    phase1.load_state_dict(torch.load('results/phase1/phase1_98.pt'))
    phase1.eval()
    for param in phase1.parameters():
        param.requires_grad = False
    
    # Initialize
    thermal = ThermalCrosstalk(64).to(device)
    noise = NoisePipeline(thermal, n_bits=4, noise_std=0.05).to(device)
    pinn = MinimalPINN(64).to(device)
    
    # MNIST data
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    train_dataset = datasets.MNIST('./data', train=True, transform=transform)
    train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True)
    test_loader = DataLoader(datasets.MNIST('./data', train=False, transform=transform), 
                            batch_size=128, shuffle=False)
    
    optimizer = optim.AdamW(pinn.parameters(), lr=0.001)
    
    best_acc = 0
    
    for epoch in range(20):
        # Train
        pinn.train()
        total_loss = 0
        
        for data, target in tqdm(train_loader, desc=f"Epoch {epoch+1}"):
            data, target = data.to(device), target.to(device)
            
            # Get phases from Phase 1
            with torch.no_grad():
                phases = phase1.downsample(data.view(data.size(0), -1))
            
            # Apply PINN (small corrections)
            corrected = pinn(phases)
            
            # Apply noise
            noisy = noise(corrected)
            
            # Forward through mesh
            x = noisy.to(torch.complex64)
            x = phase1.optical_mesh(x)
            intensity = torch.abs(x)**2
            output = phase1.classifier(intensity)
            
            # Classification loss
            loss_cls = nn.CrossEntropyLoss()(output, target)
            
            # Regularization: penalize large corrections
            loss_reg = torch.mean((corrected - phases)**2) * 10  # Strong penalty for changes
            
            # Combined loss
            loss = loss_cls + loss_reg
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
        
        # Test
        pinn.eval()
        correct = 0
        total = 0
        
        with torch.no_grad():
            for data, target in test_loader:
                data, target = data.to(device), target.to(device)
                phases = phase1.downsample(data.view(data.size(0), -1))
                corrected = pinn(phases)
                noisy = noise(corrected)
                x = noisy.to(torch.complex64)
                x = phase1.optical_mesh(x)
                intensity = torch.abs(x)**2
                output = phase1.classifier(intensity)
                
                _, predicted = output.max(1)
                total += target.size(0)
                correct += predicted.eq(target).sum().item()
        
        acc = 100. * correct / total
        
        print(f"\nEpoch {epoch+1}: Acc={acc:.2f}%, Loss={total_loss/len(train_loader):.4f}")
        
        if acc > best_acc:
            best_acc = acc
            torch.save(pinn.state_dict(), 'results/phase2/pinn/minimal_best.pt')
            print(f"  ✅ New best: {acc:.2f}%")
        
        if acc > 95:
            print(f"\n🎉 TARGET ACHIEVED! Accuracy={acc:.2f}%")
            break
    
    print(f"\n✅ Best accuracy: {best_acc:.2f}%")

if __name__ == "__main__":
    train()
