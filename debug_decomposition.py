"""
Debug script to identify where fidelity is failing
"""

import torch
import numpy as np
from src.architectures.clements_mesh import ClementsMesh
from src.decomposition import clements_decomposition, random_haar_unitary, fidelity

print("="*60)
print("DEBUGGING DECOMPOSITION ALGORITHM")
print("="*60)

device = 'cuda' if torch.cuda.is_available() else 'cpu'
N = 4  # Small size for debugging

# Generate random unitary
U_target = random_haar_unitary(N, device=device)
print(f"\n1. Generated random {N}x{N} unitary matrix")
print(f"   Shape: {U_target.shape}")
print(f"   Device: {U_target.device}")

# Check if it's unitary
I = torch.eye(N, dtype=torch.complex64, device=device)
unitarity_check = torch.norm(U_target @ U_target.conj().T - I)
print(f"   Unitarity check: {unitarity_check.item():.2e} (should be near 0)")

# Decompose
print("\n2. Decomposing into phases...")
mzi_phases, diag_phases = clements_decomposition(U_target.cpu())
print(f"   Number of MZIs: {len(mzi_phases)}")
print(f"   Expected: {N*(N-1)//2}")
print(f"   First few phases: {mzi_phases[:3]}")

# Reconstruct
print("\n3. Reconstructing matrix from phases...")
mesh = ClementsMesh(N, trainable=False, device=device)
mesh.set_phases(mzi_phases, diag_phases)
U_reconstructed = mesh.get_transfer_matrix()

# Check reconstruction
F = fidelity(U_target, U_reconstructed)
print(f"   Reconstruction fidelity: {F.item():.6f}")
if F.item() < 0.9:
    print("   ❌ LOW FIDELITY - Debugging needed")
    
    # Compare matrices
    diff = U_target - U_reconstructed
    print(f"   Max difference: {torch.max(torch.abs(diff)).item():.2e}")
    
    # Check if reconstructed is unitary
    unitarity_rec = torch.norm(U_reconstructed @ U_reconstructed.conj().T - I)
    print(f"   Reconstructed unitarity: {unitarity_rec.item():.2e}")

print("\n4. Testing single MZI block manually...")
from src.architectures.mzi_block import MZIBlock
mzi = MZIBlock(init_theta=np.pi/2, init_phi=0, device=device)
T = mzi.get_transfer_matrix()
print(f"   MZI matrix at θ=π/2:")
print(T)
print(f"   Should be 50/50 split (|T[0,1]|² ≈ 0.5)")

print("\nDebug complete!")
