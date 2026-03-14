"""
Test corrected MZI matrix
"""

import torch
import numpy as np
from src.architectures.mzi_block import MZIBlock

print("Testing corrected MZI matrix:")
print("="*60)

device = 'cuda' if torch.cuda.is_available() else 'cpu'
mzi = MZIBlock(device=device)

# Test 1: Bar state (θ=0) - light should go straight
mzi.set_phases(0.0, 0.0)
T = mzi.get_transfer_matrix()
print(f"\nBar state (θ=0):")
print(f"  T[0,0] (bar) mag² = {abs(T[0,0])**2:.3f}")
print(f"  T[1,0] (cross) mag² = {abs(T[1,0])**2:.3f}")
print(f"  Should be: bar=1.0, cross=0.0")

# Test 2: Cross state (θ=π) - light should swap
mzi.set_phases(np.pi, 0.0)
T = mzi.get_transfer_matrix()
print(f"\nCross state (θ=π):")
print(f"  T[0,0] (bar) mag² = {abs(T[0,0])**2:.3f}")
print(f"  T[1,0] (cross) mag² = {abs(T[1,0])**2:.3f}")
print(f"  Should be: bar=0.0, cross=1.0")

# Test 3: 50/50 split (θ=π/2)
mzi.set_phases(np.pi/2, 0.0)
T = mzi.get_transfer_matrix()
print(f"\n50/50 split (θ=π/2):")
print(f"  T[0,0] mag² = {abs(T[0,0])**2:.3f}")
print(f"  T[1,0] mag² = {abs(T[1,0])**2:.3f}")
print(f"  Should be: 0.5, 0.5")

# Test unitarity
I = torch.eye(2, dtype=torch.complex64, device=device)
unitarity = torch.norm(T.conj().T @ T - I)
print(f"\nUnitarity check: {unitarity:.2e} (should be near 0)")

# Test matrix values
print(f"\nFull matrix at θ=π/2:")
print(T)
