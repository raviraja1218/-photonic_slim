"""
Debug PINN training - find where it's stuck
"""

import torch
import time
from src.architectures.clements_mesh import ClementsMesh
from src.physics.thermal_crosstalk import ThermalCrosstalk
from src.physics.noise_models import NoisePipeline
from src.pinn.digital_twin import PINN_DigitalTwin, PhysicsInformedLoss
from torch.utils.data import DataLoader, TensorDataset

print("Step 1: Initializing components...")
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Device: {device}")

# Test CUDA
if device == 'cuda':
    x = torch.randn(10,10).cuda()
    print(f"✅ CUDA working: {x.device}")

print("\nStep 2: Creating mesh...")
mesh = ClementsMesh(64, trainable=False).to(device)
print("✅ Mesh created")

print("\nStep 3: Creating thermal model...")
thermal = ThermalCrosstalk(n_modes=64).to(device)
print("✅ Thermal model created")

print("\nStep 4: Creating noise pipeline...")
noise_pipeline = NoisePipeline(thermal, n_bits=4, noise_std=0.05).to(device)
print("✅ Noise pipeline created")

print("\nStep 5: Creating PINN...")
pinn = PINN_DigitalTwin(n_modes=64).to(device)
print("✅ PINN created")

print("\nStep 6: Creating loss function...")
criterion = PhysicsInformedLoss().to(device)
print("✅ Loss function created")

print("\nStep 7: Creating optimizer...")
optimizer = torch.optim.Adam(pinn.parameters(), lr=0.001)
print("✅ Optimizer created")

print("\nStep 8: Generating dataset...")
phases = torch.rand(1000, 64) * 2 * 3.14159
dataset = TensorDataset(phases)
print(f"✅ Dataset created: {len(dataset)} samples")

print("\nStep 9: Creating dataloader...")
dataloader = DataLoader(dataset, batch_size=64, shuffle=True)
print(f"✅ Dataloader created: {len(dataloader)} batches")

print("\nStep 10: Testing single batch...")
for batch_idx, (target_phases,) in enumerate(dataloader):
    target_phases = target_phases.to(device)
    print(f"✅ Batch {batch_idx} loaded: {target_phases.shape}")
    
    # Test forward pass
    compensated = pinn(target_phases)
    print(f"   PINN forward: {compensated.shape}")
    
    noisy = noise_pipeline(compensated)
    print(f"   Noise pipeline: {noisy.shape}")
    
    # Test compute_intensity
    phases_complex = target_phases.to(torch.complex64)
    output = mesh(phases_complex)
    intensity = torch.abs(output)**2
    print(f"   Mesh output: {output.shape}, Intensity: {intensity.shape}")
    
    # Test loss
    temperatures = compensated.view(-1, 8, 8)
    L_total, L_data, L_physics = criterion(intensity, intensity, temperatures)
    print(f"   Loss: total={L_total.item():.4f}, data={L_data.item():.4f}, physics={L_physics.item():.4f}")
    
    # Test backward
    L_total.backward()
    print(f"   Backward pass successful")
    optimizer.step()
    print(f"   Optimizer step successful")
    
    print(f"\n✅ All tests passed! Training should work.")
    break
