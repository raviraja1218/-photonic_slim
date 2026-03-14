"""
Test MZI matrix definition
"""

import torch
import numpy as np

def mzi_matrix(theta, phi):
    """Calculate MZI transfer matrix"""
    BS = (1/np.sqrt(2)) * torch.tensor([
        [1, 1j],
        [1j, 1]
    ], dtype=torch.complex64)
    
    P_theta = torch.diag(torch.tensor([torch.exp(1j * theta), 1.0], dtype=torch.complex64))
    P_phi = torch.diag(torch.tensor([torch.exp(1j * phi), 1.0], dtype=torch.complex64))
    
    # T = P_phi @ BS @ P_theta @ BS
    T = P_phi @ BS @ P_theta @ BS
    return T

print("Testing MZI matrix for different configurations:")

# Test 1: Bar state (θ=0)
theta = torch.tensor(0.0)
phi = torch.tensor(0.0)
T = mzi_matrix(theta, phi)
print(f"\nBar state (θ=0):")
print(f"  T[0,0] (bar) mag² = {abs(T[0,0])**2:.3f}")
print(f"  T[1,0] (cross) mag² = {abs(T[1,0])**2:.3f}")
print(f"  Should be: bar=1.0, cross=0.0")

# Test 2: Cross state (θ=π)
theta = torch.tensor(np.pi)
T = mzi_matrix(theta, phi)
print(f"\nCross state (θ=π):")
print(f"  T[0,0] (bar) mag² = {abs(T[0,0])**2:.3f}")
print(f"  T[1,0] (cross) mag² = {abs(T[1,0])**2:.3f}")
print(f"  Should be: bar=0.0, cross=1.0")

# Test 3: 50/50 split (θ=π/2)
theta = torch.tensor(np.pi/2)
T = mzi_matrix(theta, phi)
print(f"\n50/50 split (θ=π/2):")
print(f"  T[0,0] mag² = {abs(T[0,0])**2:.3f}")
print(f"  T[1,0] mag² = {abs(T[1,0])**2:.3f}")
print(f"  Should be: 0.5, 0.5")

# Test unitarity
I = torch.eye(2, dtype=torch.complex64)
unitarity = torch.norm(T.conj().T @ T - I)
print(f"\nUnitarity check: {unitarity:.2e} (should be near 0)")
