"""
Test corrected MZI with proper phase placement
"""

import torch
import numpy as np
from src.architectures.mzi_block import MZIBlock

print("Testing corrected MZI with proper phase placement")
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

# Test 4: With external phase φ
mzi.set_phases(np.pi/2, np.pi/4)
T = mzi.get_transfer_matrix()
print(f"\nWith φ=π/4:")
print(f"  T[0,0] = {T[0,0]:.3f}")
print(f"  T[0,1] = {T[0,1]:.3f}")

# Test unitarity
I = torch.eye(2, dtype=torch.complex64, device=device)
unitarity = torch.norm(T.conj().T @ T - I)
print(f"\nUnitarity check: {unitarity:.2e} (should be near 0)")

# Now test with known phases and verify we can recover them
print("\n" + "="*60)
print("Testing phase recovery with corrected MZI")
print("="*60)

theta_test = np.pi/3  # 60 degrees
phi_test = np.pi/4    # 45 degrees

mzi.set_phases(theta_test, phi_test)
U_target = mzi.get_transfer_matrix().cpu().numpy()

print(f"Set phases: θ={theta_test:.3f}, φ={phi_test:.3f}")
print("Generated matrix from these phases")

# Try to recover phases using decomposition
from src.decomposition import clements_decomposition
import torch

phases, diag = clements_decomposition(torch.from_numpy(U_target))

if len(phases) > 0:
    theta_rec, phi_rec = phases[0]
    print(f"Recovered phases: θ={theta_rec:.3f}, φ={phi_rec:.3f}")
    
    error_theta = abs(theta_rec - theta_test)
    error_phi = abs(phi_rec - phi_test)
    print(f"θ error: {error_theta:.3f}")
    print(f"φ error: {error_phi:.3f}")
    
    if error_theta < 0.01 and error_phi < 0.01:
        print("✅ Phases recovered correctly!")
    else:
        print("❌ Phase recovery failed")
