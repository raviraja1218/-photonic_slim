"""
Debug the failing case: θ=0, φ=1.047
"""

import torch
import numpy as np
from src.architectures.mzi_block import MZIBlock

device = 'cuda' if torch.cuda.is_available() else 'cpu'

theta_test = 0.0
phi_test = np.pi/3  # 1.047

print(f"Testing θ={theta_test:.3f}, φ={phi_test:.3f}")
print("="*60)

# Create MZI with these phases
mzi = MZIBlock(init_theta=theta_test, init_phi=phi_test, trainable=False, device=device)
U_target = mzi.get_transfer_matrix().detach().cpu().numpy()

print("\nFull MZI matrix:")
print(U_target)

print("\nFirst column:")
a, b = U_target[0,0], U_target[1,0]
print(f"a = {a:.6f}")
print(f"b = {b:.6f}")
print(f"|a|² = {abs(a)**2:.6f}")
print(f"|b|² = {abs(b)**2:.6f}")
print(f"angle(a) = {np.angle(a):.6f}")
print(f"angle(b) = {np.angle(b):.6f}")

# From theory, when θ=0, the matrix should be:
# [[0, e^{iφ}], [e^{iφ}, 0]] or [[0, -i e^{iφ}], [-i e^{iφ}, 0]]
print(f"\nExpected φ = {phi_test:.6f}")
print(f"angle(b) = {np.angle(b):.6f}")
print(f"angle(b) - φ = {np.angle(b) - phi_test:.6f}")
print(f"angle(b) + φ = {np.angle(b) + phi_test:.6f}")
print(f"-angle(b) = {-np.angle(b):.6f}")
print(f"π/2 - angle(b) = {np.pi/2 - np.angle(b):.6f}")
print(f"π/2 + angle(b) = {np.pi/2 + np.angle(b):.6f}")
print(f"-π/2 - angle(b) = {-np.pi/2 - np.angle(b):.6f}")
