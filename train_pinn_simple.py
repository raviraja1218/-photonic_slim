"""Simple PINN training - no physics loss initially"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
from src.architectures.clements_mesh import ClementsMesh
from src.physics.thermal_crosstalk import ThermalCrosstalk
from src.physics.noise_models import NoisePipeline
from src.pinn.simple_pinn import SimplePINN

# Setup
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Using device: {device}")

mesh = ClementsMesh(64, trainable=False).to(device)
thermal = ThermalCrosstalk(64).to(device)
noise = NoisePipeline(thermal, n_bits=4, noise_std=0.05).to(device)
pinn = SimplePINN(64).to(device)

print(f"PINN parameters: {sum(p.numel() for p in pinn.parameters()):,}")

# Dataset
phases = torch.rand(10000, 64).to(device) * 2 * np.pi
dataset = TensorDataset(phases)
loader = DataLoader(dataset, batch_size=64, shuffle=True)

# Training - just data loss, no physics
optimizer = optim.Adam(pinn.parameters(), lr=0.001)
mse = nn.MSELoss()

print("\nStarting simple training...")
for epoch in range(50):
    total_loss = 0
    for batch, in loader:
        # Forward
        comp = pinn(batch)
        noisy = noise(comp)
        
        # Get intensities
        target_intensity = torch.abs(mesh(batch.to(torch.complex64)))**2
        pred_intensity = torch.abs(mesh(noisy.to(torch.complex64)))**2
        
        # Simple MSE loss
        loss = mse(pred_intensity, target_intensity)
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    
    avg_loss = total_loss / len(loader)
    if epoch % 10 == 0:
        print(f"Epoch {epoch}: Loss = {avg_loss:.4f}")

print("\n✅ Simple training complete")

# Quick test
with torch.no_grad():
    test_phases = torch.rand(1, 64).to(device) * 2 * np.pi
    compensated = pinn(test_phases)
    noisy = noise(compensated)
    
    target_int = torch.abs(mesh(test_phases.to(torch.complex64)))**2
    pred_int = torch.abs(mesh(noisy.to(torch.complex64)))**2
    
    print(f"\nTest sample - MSE: {mse(pred_int, target_int).item():.4f}")
