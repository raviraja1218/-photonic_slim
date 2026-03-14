import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
from src.architectures.clements_mesh import ClementsMesh
from src.physics.thermal_crosstalk import ThermalCrosstalk
from src.physics.noise_models import NoisePipeline
from src.pinn.simple_pinn import SimplePINN

device = 'cuda'
print("Loading model for continued training...")
pinn = SimplePINN(64).to(device)
# Note: You'll need to save/load model properly - for now starting fresh

mesh = ClementsMesh(64, trainable=False).to(device)
thermal = ThermalCrosstalk(64).to(device)
noise = NoisePipeline(thermal, n_bits=4, noise_std=0.05).to(device)

optimizer = optim.Adam(pinn.parameters(), lr=0.0003)  # Even lower LR
mse = nn.MSELoss()

phases = torch.rand(2000, 64).to(device) * 2 * np.pi
loader = DataLoader(TensorDataset(phases), batch_size=32, shuffle=True)

print("Training 50 more epochs...")
for epoch in range(50):
    total_loss = 0
    for batch, in loader:
        comp = pinn(batch)
        noisy = noise(comp)
        
        target_int = torch.abs(mesh(batch.to(torch.complex64)))**2
        pred_int = torch.abs(mesh(noisy.to(torch.complex64)))**2
        
        loss = mse(pred_int, target_int)
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    
    if epoch % 10 == 0:
        print(f"Epoch {epoch}: Loss = {total_loss/len(loader):.4f}")

print("✅ Training complete")

# Continue for 50 more
print("\nContinuing for 50 more epochs...")
for epoch in range(50, 100):
    total_loss = 0
    for batch, in loader:
        comp = pinn(batch)
        noisy = noise(comp)
        
        target_int = torch.abs(mesh(batch.to(torch.complex64)))**2
        pred_int = torch.abs(mesh(noisy.to(torch.complex64)))**2
        
        loss = mse(pred_int, target_int)
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    
    if epoch % 10 == 0:
        print(f"Epoch {epoch}: Loss = {total_loss/len(loader):.4f}")
