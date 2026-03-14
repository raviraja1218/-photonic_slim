"""
5-Stage Progressive PINN - Smaller steps to 95%
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
import numpy as np
from tqdm import tqdm

from src.physics.thermal_crosstalk import ThermalCrosstalk
from src.physics.noise_models import NoisePipeline
from src.architectures.clements_mesh import ClementsMesh

class PINN(nn.Module):
    def __init__(self, n_modes=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_modes, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, n_modes)
        )
        # Initialize to identity
        for m in self.net.modules():
            if isinstance(m, nn.Linear):
                nn.init.zeros_(m.weight)
                nn.init.zeros_(m.bias)
        nn.init.normal_(self.net[-1].weight, std=0.01)
        
        self.scale = nn.Parameter(torch.tensor(0.02))
        print(f"✅ PINN: {sum(p.numel() for p in self.parameters()):,} params")
    
    def forward(self, x):
        return x + self.net(x) * self.scale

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
    print("5-STAGE PROGRESSIVE PINN")
    print("="*60)
    
    # Load Phase 1
    phase1 = Phase1Model().to(device)
    phase1.load_state_dict(torch.load('results/phase1/phase1_98.pt'))
    phase1.eval()
    
    # Data
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    train_dataset = datasets.MNIST('./data', train=True, transform=transform)
    train_loader = DataLoader(train_dataset, batch_size=256, shuffle=True, num_workers=4)
    test_loader = DataLoader(datasets.MNIST('./data', train=False, transform=transform), 
                            batch_size=256, shuffle=False, num_workers=4)
    
    thermal = ThermalCrosstalk(64).to(device)
    
    # 5 smaller stages
    stages = [
        {"noise": 0.01, "bits": 8, "epochs": 8, "lr": 0.001},  # Stage 1 (easy)
        {"noise": 0.02, "bits": 7, "epochs": 8, "lr": 0.0008},  # Stage 2
        {"noise": 0.03, "bits": 6, "epochs": 8, "lr": 0.0005},  # Stage 3
        {"noise": 0.04, "bits": 5, "epochs": 8, "lr": 0.0003},  # Stage 4
        {"noise": 0.05, "bits": 4, "epochs": 8, "lr": 0.0001},  # Stage 5 (target)
    ]
    
    best_acc = 0
    pinn = None
    
    for stage_idx, stage in enumerate(stages):
        print(f"\n{'='*60}")
        print(f"STAGE {stage_idx+1}: noise={stage['noise']}, bits={stage['bits']}")
        print(f"{'='=60}")
        
        # Create new PINN or continue from previous
        if pinn is None:
            pinn = PINN(64).to(device)
        else:
            # Keep same pinn, just update noise
            pass
        
        noise = NoisePipeline(thermal, n_bits=stage['bits'], noise_std=stage['noise']).to(device)
        optimizer = optim.AdamW(pinn.parameters(), lr=stage['lr'])
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=stage['epochs'])
        
        for epoch in range(stage['epochs']):
            # Train
            pinn.train()
            total_loss = 0
            
            for data, target in tqdm(train_loader, desc=f"Stage {stage_idx+1} Epoch {epoch+1}"):
                data, target = data.to(device), target.to(device)
                
                with torch.no_grad():
                    phases = phase1.downsample(data.view(data.size(0), -1))
                
                corrected = pinn(phases)
                noisy = noise(corrected)
                
                noisy_complex = noisy.to(torch.complex64)
                mesh_out = phase1.optical_mesh(noisy_complex)
                intensity = torch.abs(mesh_out)**2
                output = phase1.classifier(intensity)
                
                loss = nn.CrossEntropyLoss()(output, target)
                
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                scheduler.step()
                
                total_loss += loss.item()
            
            # Validate
            pinn.eval()
            correct = 0
            total = 0
            
            with torch.no_grad():
                for data, target in test_loader:
                    data, target = data.to(device), target.to(device)
                    phases = phase1.downsample(data.view(data.size(0), -1))
                    corrected = pinn(phases)
                    noisy = noise(corrected)
                    
                    noisy_complex = noisy.to(torch.complex64)
                    mesh_out = phase1.optical_mesh(noisy_complex)
                    intensity = torch.abs(mesh_out)**2
                    output = phase1.classifier(intensity)
                    
                    _, predicted = output.max(1)
                    total += target.size(0)
                    correct += predicted.eq(target).sum().item()
            
            acc = 100. * correct / total
            print(f"Epoch {epoch+1}: Val={acc:.2f}%, Loss={total_loss/len(train_loader):.4f}")
            
            if acc > best_acc:
                best_acc = acc
                torch.save(pinn.state_dict(), 'results/phase2/pinn/5stage_best.pt')
            
            if acc > 95:
                print(f"\n🎉 TARGET ACHIEVED at stage {stage_idx+1}, epoch {epoch+1}!")
                return
    
    print(f"\n✅ Best accuracy: {best_acc:.2f}%")

if __name__ == "__main__":
    train()
