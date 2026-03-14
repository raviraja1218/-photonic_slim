"""
Test mesh with a single known MZI
"""

import torch
import numpy as np
from src.architectures.clements_mesh import ClementsMesh
from src.architectures.mzi_block import MZIBlock

print("="*60)
print("Testing mesh with single MZI")
print("="*60)

device = 'cuda' if torch.cuda.is_available() else 'cpu'

# Create a single MZI with known phases
theta_test = np.pi/3
phi_test = np.pi/4

mzi = MZIBlock(init_theta=theta_test, init_phi=phi_test, trainable=False, device=device)
U_mzi = mzi.get_transfer_matrix().detach().cpu().numpy()

print(f"MZI phases: θ={theta_test:.3f}, φ={phi_test:.3f}")
print("MZI matrix:")
print(np.round(U_mzi, 4))

# Create a 2x2 mesh with these phases
mesh = ClementsMesh(2, trainable=False, device=device)
mesh.set_phases([(theta_test, phi_test)], [0.0, 0.0])
U_mesh = mesh.get_transfer_matrix().detach().cpu().numpy()

print("\nMesh matrix with same phases:")
print(np.round(U_mesh, 4))

# Check if they match
diff = np.max(np.abs(U_mzi - U_mesh))
print(f"\nMax difference: {diff:.2e}")

if diff < 1e-6:
    print("✅ Mesh correctly implements single MZI")
else:
    print("❌ Mesh does not match MZI")
    
    # Print both matrices for comparison
    print("\nMZI matrix:")
    print(U_mzi)
    print("\nMesh matrix:")
    print(U_mesh)
