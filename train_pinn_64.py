"""
Train 64-mode PINN with physics-informed loss
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
import os
from datetime import datetime

from src.physics.thermal_crosstalk import ThermalCrosstalk
from src.physics.noise_models import NoisePipeline
from src.pinn.loss_functions import PhysicsInformedLoss, ERLoss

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
        print(f"✅ PINN64 created: {sum(p.numel() for p in self.parameters()):,} params")
    
    def forward(self, x):
        return self.net(x/self.scale - 1) * self.scale + self.scale

def train():
    device = 'cuda'
    print("="*60)
    print("TRAINING 64-MODE PINN WITH PHYSICS LOSS")
    print("="*60)
    
    # Create run directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = f"results/phase2/pinn/run_64_{timestamp}"
    os.makedirs(run_dir, exist_ok=True)
    
    # Initialize
    thermal = ThermalCrosstalk(64).to(device)
    noise = NoisePipeline(thermal, n_bits=4, noise_std=0.05).to(device)
    pinn = PINN64(64).to(device)
    
    # Dataset
    train_phases = torch.rand(20000, 64).to(device) * 2 * np.pi
    train_loader = DataLoader(TensorDataset(train_phases), batch_size=256, shuffle=True)
    
    # Loss and optimizer
    criterion = PhysicsInformedLoss(lambda_physics=0.1)
    er_loss = ERLoss()
    optimizer = optim.Adam(pinn.parameters(), lr=0.001)
    
    # Training tracking
    losses = []
    data_losses = []
    physics_losses = []
    ers = []
    
    print("\nTraining...")
    for epoch in range(100):
        pinn.train()
        total_loss = 0
        total_data = 0
        total_physics = 0
        total_er = 0
        
        for batch in tqdm(train_loader, desc=f"Epoch {epoch+1}"):
            desired = batch[0]
            
            # Forward
            compensated = pinn(desired)
            noisy = noise(compensated)
            
            # Get intensities (simplified - would need mesh in real case)
            # For training, we use phase MSE as proxy
            loss_data = nn.MSELoss()(noisy, desired)
            
            # Physics loss
            _, _, loss_physics = criterion(noisy, desired, compensated)
            
            # Combined loss
            loss = loss_data + 0.1 * loss_physics
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            total_data += loss_data.item()
            total_physics += loss_physics.item()
            
            # Approximate ER
            er_val = -er_loss(noisy).item()
            total_er += er_val
        
        avg_loss = total_loss / len(train_loader)
        avg_data = total_data / len(train_loader)
        avg_physics = total_physics / len(train_loader)
        avg_er = total_er / len(train_loader)
        
        losses.append(avg_loss)
        data_losses.append(avg_data)
        physics_losses.append(avg_physics)
        ers.append(avg_er)
        
        if (epoch + 1) % 10 == 0:
            print(f"\nEpoch {epoch+1}:")
            print(f"  Total Loss: {avg_loss:.6f}")
            print(f"  Data Loss: {avg_data:.6f}")
            print(f"  Physics Loss: {avg_physics:.6f}")
            print(f"  Est. ER: {avg_er:.2f} dB")
            print("-" * 40)
    
    # Save model
    torch.save(pinn.state_dict(), f"{run_dir}/best_model.pt")
    torch.save(pinn.state_dict(), 'results/phase2/pinn/pinn_64.pt')
    print(f"\n✅ Model saved: {run_dir}/best_model.pt")
    
    # Save training curves
    epochs = np.arange(1, 101)
    
    # Loss curves
    plt.figure(figsize=(15, 5))
    
    plt.subplot(1, 3, 1)
    plt.plot(epochs, losses, 'b-', linewidth=2)
    plt.xlabel('Epoch')
    plt.ylabel('Total Loss')
    plt.title('Training Loss')
    plt.grid(True, alpha=0.3)
    
    plt.subplot(1, 3, 2)
    plt.plot(epochs, data_losses, 'g-', linewidth=2, label='Data Loss')
    plt.plot(epochs, physics_losses, 'r-', linewidth=2, label='Physics Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Loss Components')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.subplot(1, 3, 3)
    plt.plot(epochs, ers, 'm-', linewidth=2)
    plt.xlabel('Epoch')
    plt.ylabel('Extinction Ratio (dB)')
    plt.title('Extinction Ratio Improvement')
    plt.grid(True, alpha=0.3)
    plt.axhline(y=60, color='r', linestyle='--', label='Target 60dB')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig('figures/phase2/Ph2_Training_Curves.png', dpi=300)
    plt.savefig('figures/phase2/Ph2_Training_Curves.pdf')
    print("✅ Saved: figures/phase2/Ph2_Training_Curves.png")
    
    # Save training data
    np.savetxt(f"{run_dir}/training_losses.csv", 
               np.column_stack([epochs, losses, data_losses, physics_losses, ers]),
               delimiter=',', header='epoch,total_loss,data_loss,physics_loss,er_db')

if __name__ == "__main__":
    train()
