"""
Extended PINN training - 500 epochs with larger model
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
from tqdm import tqdm
import time
import os

from src.physics.thermal_crosstalk import ThermalCrosstalk
from src.physics.noise_models import NoisePipeline

# Slightly larger PINN
class MediumPINN(nn.Module):
    def __init__(self, n_modes=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_modes, 256),
            nn.ReLU(),
            nn.Linear(256, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, n_modes)
        )
        self.scale = nn.Parameter(torch.tensor(3.14159))
        params = sum(p.numel() for p in self.parameters())
        print(f"✅ MediumPINN created: {params:,} parameters")
    
    def forward(self, x):
        x_norm = x / self.scale - 1
        return self.net(x_norm) * self.scale + self.scale

def main():
    device = 'cuda'
    print("="*60)
    print("EXTENDED PINN TRAINING - 500 EPOCHS")
    print("="*60)
    
    # Initialize
    thermal = ThermalCrosstalk(64).to(device)
    noise = NoisePipeline(thermal, n_bits=4, noise_std=0.05).to(device)
    pinn = MediumPINN(64).to(device)
    
    # Data
    train_phases = torch.rand(20000, 64).to(device) * 2 * np.pi
    val_phases = torch.rand(5000, 64).to(device) * 2 * np.pi
    train_loader = DataLoader(TensorDataset(train_phases), batch_size=256, shuffle=True)
    val_loader = DataLoader(TensorDataset(val_phases), batch_size=256)
    
    optimizer = optim.Adam(pinn.parameters(), lr=0.001)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=500)
    mse = nn.MSELoss()
    
    best_loss = float('inf')
    start_time = time.time()
    
    for epoch in range(500):
        # Train
        pinn.train()
        train_loss = 0
        for batch in train_loader:
            desired = batch[0]
            pre = pinn(desired)
            actual = noise(pre)
            loss = mse(actual, desired)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
        
        # Validate every 50 epochs
        if (epoch + 1) % 50 == 0:
            pinn.eval()
            val_loss = 0
            with torch.no_grad():
                for batch in val_loader:
                    desired = batch[0]
                    pre = pinn(desired)
                    actual = noise(pre)
                    val_loss += mse(actual, desired).item()
            val_loss /= len(val_loader)
            
            if val_loss < best_loss:
                best_loss = val_loss
                torch.save(pinn.state_dict(), 'results/phase2/pinn/extended_best.pt')
            
            elapsed = time.time() - start_time
            print(f"\nEpoch {epoch+1}: Train Loss = {train_loss/len(train_loader):.6f}, Val Loss = {val_loss:.6f}, Time = {elapsed/60:.1f} min")
        
        scheduler.step()
    
    print(f"\n✅ Training completed in {(time.time()-start_time)/60:.1f} minutes")
    
    # Final evaluation
    print("\nEvaluating extinction ratio...")
    from src.architectures.clements_mesh import ClementsMesh
    mesh = ClementsMesh(64, trainable=False).to(device)
    pinn.load_state_dict(torch.load('results/phase2/pinn/extended_best.pt'))
    pinn.eval()
    
    test_phases = torch.rand(1000, 64).to(device) * 2 * np.pi
    
    with torch.no_grad():
        # Without PINN
        noisy = noise(test_phases)
        int_noisy = torch.abs(mesh(noisy.to(torch.complex64)))**2
        er_noisy = 10 * torch.log10(torch.max(int_noisy, 1)[0] / (torch.min(int_noisy, 1)[0] + 1e-10))
        
        # With PINN
        pre = pinn(test_phases)
        comp = noise(pre)
        int_comp = torch.abs(mesh(comp.to(torch.complex64)))**2
        er_comp = 10 * torch.log10(torch.max(int_comp, 1)[0] / (torch.min(int_comp, 1)[0] + 1e-10))
        
        print(f"\nFinal Results:")
        print(f"  Noisy ER: {er_noisy.mean().item():.2f} dB")
        print(f"  PINN ER:  {er_comp.mean().item():.2f} dB")
        print(f"  Gain:     {er_comp.mean().item() - er_noisy.mean().item():.2f} dB")

if __name__ == "__main__":
    main()
