"""
Minimal Intervention PINN - Extended to 100 epochs
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
import os

from src.physics.thermal_crosstalk import ThermalCrosstalk
from src.physics.noise_models import NoisePipeline
from src.architectures.clements_mesh import ClementsMesh

class MinimalPINN(nn.Module):
    """PINN that learns only small corrections"""
    def __init__(self, n_modes=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_modes, 64),
            nn.Tanh(),
            nn.Linear(64, n_modes)
        )
        # Initialize to near-zero
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.zeros_(m.weight)
                nn.init.zeros_(m.bias)
        
        self.scale = 0.1
        print(f"✅ MinimalPINN: {sum(p.numel() for p in self.parameters()):,} params")
    
    def forward(self, x):
        correction = self.net(x) * self.scale
        return x + correction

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
    print("MINIMAL PINN - EXTENDED TO 100 EPOCHS")
    print("="*60)
    
    # Load Phase 1
    phase1 = Phase1Model().to(device)
    phase1.load_state_dict(torch.load('results/phase1/phase1_98.pt'))
    phase1.eval()
    for param in phase1.parameters():
        param.requires_grad = False
    
    # Initialize
    thermal = ThermalCrosstalk(64).to(device)
    noise = NoisePipeline(thermal, n_bits=4, noise_std=0.05).to(device)
    pinn = MinimalPINN(64).to(device)
    
    # Data
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    train_dataset = datasets.MNIST('./data', train=True, transform=transform)
    train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True)
    test_loader = DataLoader(datasets.MNIST('./data', train=False, transform=transform), 
                            batch_size=128, shuffle=False)
    
    optimizer = optim.AdamW(pinn.parameters(), lr=0.001)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=100)
    
    # Tracking
    history = {'epoch': [], 'accuracy': [], 'loss': []}
    best_acc = 0
    
    for epoch in range(1, 101):
        # Train
        pinn.train()
        total_loss = 0
        
        for data, target in tqdm(train_loader, desc=f"Epoch {epoch}"):
            data, target = data.to(device), target.to(device)
            
            with torch.no_grad():
                phases = phase1.downsample(data.view(data.size(0), -1))
            
            corrected = pinn(phases)
            noisy = noise(corrected)
            
            x = noisy.to(torch.complex64)
            x = phase1.optical_mesh(x)
            intensity = torch.abs(x)**2
            output = phase1.classifier(intensity)
            
            loss_cls = nn.CrossEntropyLoss()(output, target)
            loss_reg = torch.mean((corrected - phases)**2) * 10
            
            loss = loss_cls + loss_reg
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
        
        scheduler.step()
        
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
        avg_loss = total_loss / len(train_loader)
        
        history['epoch'].append(epoch)
        history['accuracy'].append(acc)
        history['loss'].append(avg_loss)
        
        print(f"\nEpoch {epoch}: Acc={acc:.2f}%, Loss={avg_loss:.4f}")
        
        if acc > best_acc:
            best_acc = acc
            torch.save(pinn.state_dict(), 'results/phase2/pinn/minimal_best.pt')
            print(f"  ✅ New best: {acc:.2f}%")
        
        if acc > 95:
            print(f"\n🎉 TARGET ACHIEVED! Accuracy={acc:.2f}%")
            break
    
    print(f"\n✅ Training complete. Best accuracy: {best_acc:.2f}%")
    
    # Plot training curve
    plt.figure(figsize=(10, 5))
    plt.plot(history['epoch'], history['accuracy'], 'b-', linewidth=2)
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy (%)')
    plt.title('Minimal PINN Training Progress')
    plt.grid(True, alpha=0.3)
    plt.axhline(y=95, color='r', linestyle='--', label='Target (95%)')
    plt.legend()
    plt.savefig('figures/phase2/minimal_pinn_progress.png', dpi=300)
    print("✅ Saved training curve to figures/phase2/minimal_pinn_progress.png")

if __name__ == "__main__":
    train()
