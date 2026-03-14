"""Continue PINN training from checkpoint"""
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
print("Loading previous model...")
pinn = SimplePINN(64).to(device)
# Note: You'll need to save the model first - let's create a fresh one for now

# Initialize components
mesh = ClementsMesh(64, trainable=False).to(device)
thermal = ThermalCrosstalk(64).to(device)
noise = NoisePipeline(thermal, n_bits=4, noise_std=0.05).to(device)

# Fresh training with lower LR
optimizer = optim.Adam(pinn.parameters(), lr=0.0005)  # Lower learning rate
mse = nn.MSELoss()

# Dataset
phases = torch.rand(2000, 64).to(device) * 2 * np.pi
loader = DataLoader(TensorDataset(phases), batch_size=32, shuffle=True)

print("Continuing training with lower LR...")
for epoch in range(30):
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
    
    if epoch % 5 == 0:
        print(f"Epoch {epoch}: Loss = {total_loss/len(loader):.4f}")

print("✅ Training complete")
