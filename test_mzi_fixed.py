"""
Test fixed MZI block with theoretical matrix
"""

import torch
import numpy as np
from src.architectures.mzi_block import MZIBlock

device = 'cuda' if torch.cuda.is_available() else 'cpu'

print("Testing fixed MZI block")
print("="*60)

# Test θ=0, φ=π/3
theta_test = 0.0
phi_test = np.pi/3

mzi = MZIBlock(init_theta=theta_test, init_phi=phi_test, trainable=False, device=device)
T = mzi.get_transfer_matrix().detach().cpu().numpy()

print(f"\nθ={theta_test:.3f}, φ={phi_test:.3f}")
print("Transfer matrix:")
print(T)

print("\nFirst column:")
print(f"T[0,0] = {T[0,0]:.6f}")
print(f"T[1,0] = {T[1,0]:.6f}")
print(f"|T[0,0]|² = {abs(T[0,0])**2:.6f}")
print(f"|T[1,0]|² = {abs(T[1,0])**2:.6f}")
print(f"angle(T[0,0]) = {np.angle(T[0,0]):.6f}")
print(f"angle(T[1,0]) = {np.angle(T[1,0]):.6f}")

# Theoretical should be: T[1,0] = -i sin(θ/2) = 0, T[0,1] = -i sin(θ/2)e^{iφ} = 0
# Actually for θ=0, the matrix should be [[e^{iφ}, 0], [0, 1]]
print("\nTheoretical for θ=0:")
print(f"e^(iφ) = {np.exp(1j*phi_test):.6f}")

# Test θ=π/2, φ=π/4
theta_test = np.pi/2
phi_test = np.pi/4

mzi.set_phases(theta_test, phi_test)
T = mzi.get_transfer_matrix().detach().cpu().numpy()

print(f"\nθ={theta_test:.3f}, φ={phi_test:.3f}")
print("Transfer matrix:")
print(T)

print("\nFirst column:")
print(f"T[0,0] = {T[0,0]:.6f}")
print(f"T[1,0] = {T[1,0]:.6f}")
print(f"|T[0,0]|² = {abs(T[0,0])**2:.6f}")
print(f"|T[1,0]|² = {abs(T[1,0])**2:.6f}")

# Theoretical for θ=π/2: cos(π/4)=sin(π/4)=0.7071
print("\nTheoretical for θ=π/2:")
print(f"cos(θ/2)e^(iφ) = {0.7071*np.exp(1j*phi_test):.6f}")
print(f"-i sin(θ/2) = {-1j*0.7071:.6f}")
