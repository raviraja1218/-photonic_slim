"""
IMPROVED PINN - With auxiliary loss to escape plateau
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
        print(f"✅ PINN: {sum(p.numel() for p in self.parameters()):,} params")
    
    def forward(self, x):
        return self.net(x/self.scale - 1) * self.scale + self.scale

def train_epoch(model, mesh, noise, loader, optimizer, device, epoch):
    model.train()
    total_er = 0
    total_mse = 0
    
    pbar = tqdm(loader, desc=f"Epoch {epoch+1}")
    for batch in pbar:
        desired = batch[0].to(device)
        
        # Forward
        pre = model(desired)
        actual = noise(pre)
        
        # Get intensities
        int_actual = torch.abs(mesh(actual.to(torch.complex64)))**2
        int_desired = torch.abs(mesh(desired.to(torch.complex64)))**2
        
        # Compute ER
        max_val = torch.max(int_actual, dim=1)[0]
        min_val = torch.min(int_actual, dim=1)[0] + 1e-10
        er = 10 * torch.log10(max_val / min_val)
        er_loss = -torch.mean(er)
        
        # MSE loss (auxiliary)
        mse_loss = nn.MSELoss()(int_actual, int_desired)
        
        # Combined loss - ER dominant but MSE helps escape plateaus
        loss = er_loss + 0.1 * mse_loss
        
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        
        total_er += er.mean().item()
        total_mse += mse_loss.item()
        
        pbar.set_postfix({'er': f'{er.mean():.2f}dB', 'mse': f'{mse_loss.item():.4f}'})
    
    return total_er / len(loader), total_mse / len(loader)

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
    print("IMPROVED PINN - WITH AUXILIARY MSE LOSS")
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
    
    # Optimizer with higher LR to escape plateau
    optimizer = optim.Adam(model.parameters(), lr=0.005)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=200)
    
    best_er = 0
    plateau_count = 0
    
    for epoch in range(200):
        train_er, train_mse = train_epoch(model, mesh, noise, train_loader, optimizer, device, epoch)
        
        if (epoch + 1) % 10 == 0:
            val_er = validate(model, mesh, noise, val_loader, device)
            print(f"\nEpoch {epoch+1}: Train ER={train_er:.2f}dB, MSE={train_mse:.4f}, Val ER={val_er:.2f}dB")
            
            if val_er > best_er:
                best_er = val_er
                torch.save(model.state_dict(), 'results/phase2/pinn/best_v3.pt')
                print(f"✅ New best: {best_er:.2f}dB")
                plateau_count = 0
            else:
                plateau_count += 1
            
            # If plateauing for 30 epochs, increase LR temporarily
            if plateau_count >= 30:
                for g in optimizer.param_groups:
                    g['lr'] *= 2
                print(f"⚠️ Plateau detected, increasing LR to {optimizer.param_groups[0]['lr']:.5f}")
                plateau_count = 0
            
            if best_er >= 60:
                print(f"\n🎉 TARGET ACHIEVED! 60 dB")
                break
            
            print("-" * 40)
        
        scheduler.step()

if __name__ == "__main__":
    main()
