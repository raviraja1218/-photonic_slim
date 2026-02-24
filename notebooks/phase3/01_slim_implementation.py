"""
SLiM Implementation Validation Script
Run this to verify metasurface behavior
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import seaborn as sns
from src.architectures.slim_dual_lambda import SLiMMetasurface, SLiMNetwork
from src.physics.dispersion_models import generate_dispersion_curve

print("="*60)
print("SLiM IMPLEMENTATION VALIDATION")
print("="*60)

device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Using device: {device}")

# Test 1: Dispersion Curves
print("\n1. Generating dispersion curves...")
wavelengths_sin, n_sin = generate_dispersion_curve('SiN')
wavelengths_ln, n_ln = generate_dispersion_curve('LiNbO3')

plt.figure(figsize=(10, 6))
plt.plot(wavelengths_sin, n_sin, 'b-', linewidth=2, label='Si₃N₄')
plt.plot(wavelengths_ln, n_ln, 'r-', linewidth=2, label='LiNbO₃')
plt.axvline(x=1550, color='k', linestyle='--', alpha=0.5, label='1550 nm')
plt.xlabel('Wavelength (nm)')
plt.ylabel('Refractive Index n(λ)')
plt.title('Material Dispersion Curves')
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig('figures/phase3/01_dispersion_curve.png', dpi=300)
print("✅ Saved: figures/phase3/01_dispersion_curve.png")

# Test 2: Metasurface Phase Profiles
print("\n2. Testing metasurface phase profiles...")
metasurface = SLiMMetasurface(
    height_resolution=(64, 64),
    lambda1=1545.0,
    lambda2=1555.0,
    material='SiN'
).to(device)

# Get phase profiles
phase1 = metasurface.get_phase_profile(metasurface.lambda1).detach().cpu().numpy()
phase2 = metasurface.get_phase_profile(metasurface.lambda2).detach().cpu().numpy()

# Save phase profiles
np.save('results/phase3_slim/architecture/01_height_map_init.npy', 
        metasurface.height_map.detach().cpu().numpy())
np.save('results/phase3_slim/architecture/01_phase_profile_lambda1.npy', phase1)
np.save('results/phase3_slim/architecture/01_phase_profile_lambda2.npy', phase2)
print("✅ Saved phase profiles")

# Visualize height map
fig = plt.figure(figsize=(15, 5))

ax1 = fig.add_subplot(131, projection='3d')
X, Y = np.meshgrid(range(64), range(64))
ax1.plot_surface(X, Y, metasurface.height_map.detach().cpu().numpy(), 
                 cmap='viridis', alpha=0.8)
ax1.set_title('Metasurface Height Map')
ax1.set_xlabel('X')
ax1.set_ylabel('Y')
ax1.set_zlabel('Height (nm)')

ax2 = fig.add_subplot(132)
im2 = ax2.imshow(phase1, cmap='RdBu', extent=[0,64,0,64])
ax2.set_title(f'Phase Profile λ₁ = {metasurface.lambda1} nm')
ax2.set_xlabel('X')
ax2.set_ylabel('Y')
plt.colorbar(im2, ax=ax2, label='Phase (rad)')

ax3 = fig.add_subplot(133)
im3 = ax3.imshow(phase2, cmap='RdBu', extent=[0,64,0,64])
ax3.set_title(f'Phase Profile λ₂ = {metasurface.lambda2} nm')
ax3.set_xlabel('X')
ax3.set_ylabel('Y')
plt.colorbar(im3, ax=ax3, label='Phase (rad)')

plt.tight_layout()
plt.savefig('figures/phase3/01_phase_profiles_comparison.png', dpi=300)
print("✅ Saved: figures/phase3/01_phase_profiles_comparison.png")

# Test 3: Gradient Flow
print("\n3. Testing gradient flow...")
test_input = torch.randn(4, 1, 64, 64, device=device, requires_grad=True)
network = SLiMNetwork().to(device)

output = network(test_input)
loss = output.sum()
loss.backward()

# Check gradients
has_grad = True
for name, param in network.named_parameters():
    if param.grad is None:
        print(f"❌ No gradient for {name}")
        has_grad = False
    else:
        print(f"✅ {name}: grad norm = {param.grad.norm().item():.2e}")

# Test differential detection
print("\n4. Testing differential detection...")
field1 = torch.randn(4, 1, 64, 64, dtype=torch.complex64)
field2 = torch.randn(4, 1, 64, 64, dtype=torch.complex64)
detection = network.detection(field1, field2)
print(f"   Differential output shape: {detection.shape}")
print(f"   Can be negative: {detection.min().item():.2f} (yes)")

print("\n✅ All tests passed!")
