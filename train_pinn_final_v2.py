"""
PROPERLY SIZED FINAL PINN - <100K parameters
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
from tqdm import tqdm
import time
import os

from src.architectures.clements_mesh import ClementsMesh
from src.physics.thermal_crosstalk import ThermalCrosstalk
from src.physics.noise_models import NoisePipeline

# ============================================
# PROPER SIZE - 82K parameters (like ProperPINN)
# ============================================
class ProperPINN(nn.Module):
    """82K parameter PINN - proven to work"""
    def __init__(self, n_modes=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_modes, 128),
            nn.ReLU(),
            nn.Linear(128, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, n_modes),
            nn.Tanh()
        )
        self.scale = nn.Parameter(torch.tensor(3.14159))
        params = sum(p.numel() for p in self.parameters())
        print(f"✅ ProperPINN: {params:,} parameters")
    
    def forward(self, x):
        return (self.net(x/self.scale - 1) + 1) * self.scale

# ============================================
# DIRECT ER LOSS
# ============================================
def train_epoch(model, mesh, noise, loader, optimizer, device):
    model.train()
    total_er = 0
    
    for batch in tqdm(loader, desc="Training"):
        desired = batch[0].to(device)
        
        # Forward
        pre = model(desired)
        actual = noise(pre)
        int_actual = torch.abs(mesh(actual.to(torch.complex64)))**2
        
        # Compute ER
        max_val = torch.max(int_actual, dim=1)[0]
        min_val = torch.min(int_actual, dim=1)[0] + 1e-10
        er = 10 * torch.log10(max_val / min_val)
        loss = -torch.mean(er)  # Direct ER maximization
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        total_er += er.mean().item()
    
    return total_er / len(loader)

def validate(model, mesh, noise, loader, device):
    model.eval()
    ers = []
    with torch.no_grad():
        for batch in loader:
            desired = batch[0].to(device)
            pre = model(desired)
            actual = noise(pre)
            int_actual = torch.abs(mesh(actual.to(torch.complex64)))**2
            max_val = torch.max(int_actual, dim=1)[0]
            min_val = torch.min(int_actual, dim=1)[0] + 1e-10
            er = 10 * torch.log10(max_val / min_val)
            ers.extend(er.cpu().numpy())
    return np.mean(ers)

def main():
    device = 'cuda'
    print("="*60)
    print("FINAL PINN - 82K PARAMETERS")
    print("="*60)
    
    # Initialize
    mesh = ClementsMesh(64).to(device)
    thermal = ThermalCrosstalk(64).to(device)
    noise = NoisePipeline(thermal, n_bits=4, noise_std=0.05).to(device)
    model = ProperPINN(64).to(device)
    
    # Data
    train_phases = torch.rand(20000, 64).to(device) * 2 * np.pi
    val_phases = torch.rand(5000, 64).to(device) * 2 * np.pi
    train_loader = DataLoader(TensorDataset(train_phases), batch_size=256, shuffle=True)
    val_loader = DataLoader(TensorDataset(val_phases), batch_size=256)
    
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    best_er = 0
    for epoch in range(200):
        train_er = train_epoch(model, mesh, noise, train_loader, optimizer, device)
        
        if (epoch + 1) % 20 == 0:
            val_er = validate(model, mesh, noise, val_loader, device)
            print(f"\nEpoch {epoch+1}: Train ER={train_er:.2f}dB, Val ER={val_er:.2f}dB")
            
            if val_er > best_er:
                best_er = val_er
                torch.save(model.state_dict(), 'results/phase2/pinn/final_proper.pt')
                print(f"✅ New best: {best_er:.2f}dB")
            
            if best_er >= 60:
                print(f"\n🎉 TARGET ACHIEVED! 60 dB")
                break

if __name__ == "__main__":
    main()
