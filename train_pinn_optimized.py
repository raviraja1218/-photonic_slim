"""Optimized simple PINN training - MUCH FASTER"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import time
from src.architectures.clements_mesh import ClementsMesh
from src.physics.thermal_crosstalk import ThermalCrosstalk
from src.physics.noise_models import NoisePipeline
from src.pinn.simple_pinn import SimplePINN

# Setup
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Using device: {device}")

# Initialize components
print("Initializing...")
mesh = ClementsMesh(64, trainable=False).to(device)
thermal = ThermalCrosstalk(64).to(device)
noise = NoisePipeline(thermal, n_bits=4, noise_std=0.05).to(device)
pinn = SimplePINN(64).to(device)

print(f"PINN parameters: {sum(p.numel() for p in pinn.parameters()):,}")

# Smaller dataset for testing (1000 instead of 10000)
print("Creating dataset...")
phases = torch.rand(1000, 64).to(device) * 2 * np.pi
dataset = TensorDataset(phases)
loader = DataLoader(dataset, batch_size=32, shuffle=True)  # Smaller batches

# Training
optimizer = optim.Adam(pinn.parameters(), lr=0.001)
mse = nn.MSELoss()

print("\nStarting training (this will be slow but will show progress)...")
print("-" * 50)

for epoch in range(20):  # Only 20 epochs
    start_time = time.time()
    total_loss = 0
    
    for batch_idx, (batch,) in enumerate(loader):
        # Forward pass
        comp = pinn(batch)
        noisy = noise(comp)
        
        # Convert to complex (this is expensive but necessary)
        batch_complex = batch.to(torch.complex64)
        noisy_complex = noisy.to(torch.complex64)
        
        # Get intensities
        target_intensity = torch.abs(mesh(batch_complex))**2
        pred_intensity = torch.abs(mesh(noisy_complex))**2
        
        # Loss
        loss = mse(pred_intensity, target_intensity)
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        
        # Show progress within epoch
        if batch_idx % 5 == 0:
            print(f"  Batch {batch_idx}/{len(loader)}", end='\r')
    
    avg_loss = total_loss / len(loader)
    epoch_time = time.time() - start_time
    print(f"Epoch {epoch:2d}: Loss = {avg_loss:.4f} | Time = {epoch_time:.1f}s")

print("\n✅ Training complete")

# Quick test
print("\nTesting...")
with torch.no_grad():
    test_phases = torch.rand(1, 64).to(device) * 2 * np.pi
    compensated = pinn(test_phases)
    noisy = noise(compensated)
    
    target_int = torch.abs(mesh(test_phases.to(torch.complex64)))**2
    pred_int = torch.abs(mesh(noisy.to(torch.complex64)))**2
    
    test_loss = mse(pred_int, target_int).item()
    print(f"Test MSE: {test_loss:.4f}")
    
    # Calculate extinction ratio improvement
    er_target = 10 * torch.log10(torch.max(target_int) / (torch.min(target_int) + 1e-10))
    er_pred = 10 * torch.log10(torch.max(pred_int) / (torch.min(pred_int) + 1e-10))
    print(f"Target ER: {er_target.item():.2f} dB")
    print(f"Predicted ER: {er_pred.item():.2f} dB")
