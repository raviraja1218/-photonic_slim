"""
Test the fixed decomposition implementation
"""

import torch
import numpy as np
from src.architectures.clements_mesh import ClementsMesh
from src.decomposition import clements_decomposition, random_haar_unitary, fidelity

print("="*60)
print("TESTING FIXED DECOMPOSITION")
print("="*60)

device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Using device: {device}")

# Test for different sizes
for N in [2, 3, 4, 8]:
    print(f"\n--- Testing N={N} ---")
    
    # Generate random unitary
    U_target = random_haar_unitary(N, device=device)
    
    # Check unitarity
    I = torch.eye(N, dtype=torch.complex64, device=device)
    unitarity = torch.norm(U_target @ U_target.conj().T - I).item()
    print(f"  Target unitarity: {unitarity:.2e}")
    
    # Decompose
    mzi_phases, diag_phases = clements_decomposition(U_target.cpu())
    print(f"  Number of MZIs: {len(mzi_phases)} (expected {N*(N-1)//2})")
    
    # Reconstruct
    mesh = ClementsMesh(N, trainable=False, device=device)
    mesh.set_phases(mzi_phases, diag_phases)
    U_reconstructed = mesh.get_transfer_matrix()
    
    # Check fidelity
    F = fidelity(U_target, U_reconstructed).item()
    print(f"  Reconstruction fidelity: {F:.8f}")
    
    # Check reconstructed unitarity
    rec_unitarity = torch.norm(U_reconstructed @ U_reconstructed.conj().T - I).item()
    print(f"  Reconstructed unitarity: {rec_unitarity:.2e}")
    
    if F > 0.99:
        print("  ✅ PASSED")
    else:
        print("  ❌ FAILED - fidelity too low")

print("\nTest complete!")
