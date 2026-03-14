"""
Balanced PINN training - optimize both ER and accuracy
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

class BalancedPINN(nn.Module):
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
        print(f"✅ BalancedPINN: {sum(p.numel() for p in self.parameters()):,} params")
    
    def forward(self, x):
        return self.net(x/self.scale - 1) * self.scale + self.scale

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
    print("BALANCED PINN TRAINING")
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
    pinn = BalancedPINN(64).to(device)
    
    # MNIST data
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    train_dataset = datasets.MNIST('./data', train=True, transform=transform)
    train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True)
    test_loader = DataLoader(datasets.MNIST('./data', train=False, transform=transform), 
                            batch_size=128, shuffle=False)
    
    optimizer = optim.AdamW(pinn.parameters(), lr=0.0001)
    
    best_acc = 0
    
    for epoch in range(30):
        # Train
        pinn.train()
        for data, target in tqdm(train_loader, desc=f"Epoch {epoch+1}"):
            data, target = data.to(device), target.to(device)
            
            # Get phases
            phases = phase1.downsample(data.view(data.size(0), -1))
            
            # Apply PINN and noise
            compensated = pinn(phases)
            noisy = noise(compensated)
            
            # Forward through mesh
            x = noisy.to(torch.complex64)
            x = phase1.optical_mesh(x)
            intensity = torch.abs(x)**2
            output = phase1.classifier(intensity)
            
            # Classification loss
            loss_cls = nn.CrossEntropyLoss()(output, target)
            
            # ER loss (light weight)
            max_vals = torch.max(noisy, dim=1)[0]
            min_vals = torch.min(noisy, dim=1)[0] + 1e-10
            er_db = 10 * torch.log10(max_vals / min_vals)
            loss_er = -0.01 * torch.mean(er_db)  # Very small weight
            
            # Combined loss - focus on accuracy
            loss = loss_cls + loss_er
            
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(pinn.parameters(), 1.0)
            optimizer.step()
        
        # Test
        pinn.eval()
        correct = 0
        total = 0
        ers = []
        
        with torch.no_grad():
            for data, target in test_loader:
                data, target = data.to(device), target.to(device)
                phases = phase1.downsample(data.view(data.size(0), -1))
                compensated = pinn(phases)
                noisy = noise(compensated)
                x = noisy.to(torch.complex64)
                x = phase1.optical_mesh(x)
                intensity = torch.abs(x)**2
                output = phase1.classifier(intensity)
                
                _, predicted = output.max(1)
                total += target.size(0)
                correct += predicted.eq(target).sum().item()
                
                # ER
                max_vals = torch.max(noisy, dim=1)[0]
                min_vals = torch.min(noisy, dim=1)[0] + 1e-10
                er = 10 * torch.log10(max_vals / min_vals)
                ers.append(er.mean().item())
        
        acc = 100. * correct / total
        mean_er = np.mean(ers)
        
        print(f"\nEpoch {epoch+1}: Acc={acc:.2f}%, ER={mean_er:.2f}dB")
        
        if acc > best_acc:
            best_acc = acc
            torch.save(pinn.state_dict(), 'results/phase2/pinn/balanced_best.pt')
            print(f"  ✅ New best: {acc:.2f}%")
        
        if acc > 95:
            print(f"\n🎉 TARGET ACHIEVED! Accuracy={acc:.2f}%")
            break
    
    print(f"\n✅ Best accuracy: {best_acc:.2f}%")

if __name__ == "__main__":
    train()
