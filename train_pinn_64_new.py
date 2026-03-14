"""
Train 64-mode PINN using new 98.38% model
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

class PINN64(nn.Module):
    def __init__(self, n_modes=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_modes, 256),
            nn.ReLU(),
            nn.Linear(256, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, n_modes)
        )
        self.scale = nn.Parameter(torch.tensor(3.14159))
    
    def forward(self, x):
        return self.net(x/self.scale - 1) * self.scale + self.scale

def train():
    device = 'cuda'
    print("="*60)
    print("TRAINING 64-MODE PINN (for 98.38% model)")
    print("="*60)
    
    # Create run dir
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = f"results/phase2/pinn/run_64_new_{timestamp}"
    
    # Initialize
    thermal = ThermalCrosstalk(64).to(device)
    noise = NoisePipeline(thermal, n_bits=4, noise_std=0.05).to(device)
    pinn = PINN64(64).to(device)
    
    # Dataset
    train_phases = torch.rand(20000, 64).to(device) * 2 * np.pi
    train_loader = DataLoader(TensorDataset(train_phases), batch_size=256, shuffle=True)
    
    optimizer = optim.Adam(pinn.parameters(), lr=0.001)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=100)
    mse = nn.MSELoss()
    
    losses = []
    print("\nTraining...")
    
    for epoch in range(100):
        pinn.train()
        total_loss = 0
        
        for batch in tqdm(train_loader, desc=f"Epoch {epoch+1}"):
            desired = batch[0]
            
            # Forward
            pre = pinn(desired)
            actual = noise(pre)
            
            loss = mse(actual, desired)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
        
        avg_loss = total_loss / len(train_loader)
        losses.append(avg_loss)
        scheduler.step()
        
        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1}: Loss = {avg_loss:.6f}")
    
    # Save model
    torch.save(pinn.state_dict(), 'results/phase2/pinn/pinn_64_new.pt')
    print(f"\n✅ Saved: results/phase2/pinn/pinn_64_new.pt")
    
    # Plot loss curve
    plt.figure(figsize=(10, 6))
    plt.plot(losses)
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('PINN Training Loss')
    plt.grid(True)
    plt.savefig('figures/phase2/Ph2_PINN_Loss_64.png')

if __name__ == "__main__":
    train()
