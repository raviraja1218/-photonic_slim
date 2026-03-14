"""
Test θ=0 case with fixed MZI block
"""

import torch
import numpy as np
from src.architectures.mzi_block import MZIBlock

device = 'cuda' if torch.cuda.is_available() else 'cpu'

print("Testing MZI block with θ=0, φ=π/3")
print("="*60)

mzi = MZIBlock(init_theta=0.0, init_phi=np.pi/3, trainable=False, device=device)
T = mzi.get_transfer_matrix().detach().cpu().numpy()

print("\nTransfer matrix:")
print(T)

print("\nFirst column:")
print(f"T[0,0] = {T[0,0]:.6f}")
print(f"T[1,0] = {T[1,0]:.6f}")
print(f"|T[0,0]|² = {abs(T[0,0])**2:.6f}")
print(f"|T[1,0]|² = {abs(T[1,0])**2:.6f}")
print(f"angle(T[0,0]) = {np.angle(T[0,0]):.6f}")
print(f"angle(T[1,0]) = {np.angle(T[1,0]):.6f}")

# Theoretical matrix for θ=0 should be:
# [[0, e^{iφ}], [e^{iφ}, 0]]
print("\nTheoretical for θ=0:")
print(f"e^(iφ) = {np.exp(1j*np.pi/3):.6f}")
