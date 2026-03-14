"""
Improved PINN training with better architecture and loss
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
from datetime import datetime

from src.physics.thermal_crosstalk import ThermalCrosstalk
from src.physics.noise_models import NoisePipeline

class ImprovedPINN(nn.Module):
    """Larger PINN with residual connections"""
    def __init__(self, n_modes=64):
        super().__init__()
        # Encoder
        self.enc1 = nn.Linear(n_modes, 512)
        self.enc2 = nn.Linear(512, 1024)
        
        # Residual blocks
        self.res1 = nn.Linear(1024, 1024)
        self.res2 = nn.Linear(1024, 1024)
        self.res3 = nn.Linear(1024, 1024)
        
        # Decoder
        self.dec1 = nn.Linear(1024, 512)
        self.dec2 = nn.Linear(512, 256)
        self.dec3 = nn.Linear(256, n_modes)
        
        self.act = nn.ReLU()
        self.scale = nn.Parameter(torch.tensor(3.14159))
        
        print(f"✅ ImprovedPINN params: {sum(p.numel() for p in self.parameters()):,}")
    
    def forward(self, x):
        x = x / self.scale - 1
        
        # Encoder
        x = self.act(self.enc1(x))
        x = self.act(self.enc2(x))
        
        # Residual blocks
        residual = x
        x = self.act(self.res1(x)) + residual
        residual = x
        x = self.act(self.res2(x)) + residual
        residual = x
        x = self.act(self.res3(x)) + residual
        
        # Decoder
        x = self.act(self.dec1(x))
        x = self.act(self.dec2(x))
        x = self.dec3(x)
        
        return (x + 1) * self.scale

def train():
    device = 'cuda'
    print("="*60)
    print("IMPROVED PINN TRAINING")
    print("="*60)
    
    # Initialize
    thermal = ThermalCrosstalk(64).to(device)
    noise = NoisePipeline(thermal, n_bits=4, noise_std=0.05).to(device)
    pinn = ImprovedPINN(64).to(device)
    
    # Dataset
    train_phases = torch.rand(50000, 64).to(device) * 2 * np.pi
    train_loader = DataLoader(TensorDataset(train_phases), batch_size=256, shuffle=True)
    
    # Loss: combination of MSE and ER maximization
    mse = nn.MSELoss()
    optimizer = optim.AdamW(pinn.parameters(), lr=0.001, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=100)
    
    best_loss = float('inf')
    
    for epoch in range(100):
        pinn.train()
        total_loss = 0
        
        for batch in tqdm(train_loader, desc=f"Epoch {epoch+1}"):
            desired = batch[0]
            
            # Forward
            pre = pinn(desired)
            actual = noise(pre)
            
            # MSE loss
            loss_mse = mse(actual, desired)
            
            # ER approximation (encourage high contrast)
            actual_phases = actual
            loss_er = -torch.mean(torch.std(actual_phases, dim=1))  # Encourage variation
            
            # Combined loss
            loss = loss_mse + 0.01 * loss_er
            
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(pinn.parameters(), 1.0)
            optimizer.step()
            
            total_loss += loss.item()
        
        avg_loss = total_loss / len(train_loader)
        scheduler.step()
        
        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1}: Loss = {avg_loss:.6f}")
            
            if avg_loss < best_loss:
                best_loss = avg_loss
                torch.save(pinn.state_dict(), 'results/phase2/pinn/pinn_improved.pt')
                print(f"  ✅ New best model saved")
    
    print(f"\n✅ Training complete")

if __name__ == "__main__":
    train()
