"""
Train PINN for 32-mode system
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
from tqdm import tqdm

from src.physics.thermal_crosstalk import ThermalCrosstalk
from src.physics.noise_models import NoisePipeline

class PINN32(nn.Module):
    def __init__(self, n_modes=32):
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
        print(f"✅ PINN32 created: {sum(p.numel() for p in self.parameters()):,} params")
    
    def forward(self, x):
        return self.net(x/self.scale - 1) * self.scale + self.scale

def train():
    device = 'cuda'
    print("="*60)
    print("TRAINING PINN FOR 32 MODES")
    print("="*60)
    
    # Initialize
    thermal = ThermalCrosstalk(32).to(device)
    noise = NoisePipeline(thermal, n_bits=4, noise_std=0.05).to(device)
    pinn = PINN32(32).to(device)
    
    # Dataset
    train_phases = torch.rand(20000, 32).to(device) * 2 * np.pi
    train_loader = DataLoader(TensorDataset(train_phases), batch_size=256, shuffle=True)
    
    optimizer = optim.Adam(pinn.parameters(), lr=0.001)
    
    print("\nTraining...")
    for epoch in range(50):
        pinn.train()
        total_loss = 0
        
        for batch in tqdm(train_loader, desc=f"Epoch {epoch+1}"):
            desired = batch[0]
            
            # Forward
            pre = pinn(desired)
            actual = noise(pre)
            
            # Simple MSE loss on phases
            loss = nn.MSELoss()(actual, desired)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
        
        if (epoch + 1) % 10 == 0:
            avg_loss = total_loss / len(train_loader)
            print(f"Epoch {epoch+1}: Loss = {avg_loss:.6f}")
    
    # Save model
    torch.save(pinn.state_dict(), 'results/phase2/pinn/pinn_32.pt')
    print("\n✅ Saved: results/phase2/pinn/pinn_32.pt")

if __name__ == "__main__":
    train()
