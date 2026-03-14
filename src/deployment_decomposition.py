"""
Direct formula from observed data:
θ = π - 2 * arcsin(|b|/r)
φ = -(arg(b) - arg(a))
"""

import torch
import numpy as np

def direct_decomposition(U):
    N = U.shape[0]
    U_copy = U.clone().detach().cpu().numpy()
    
    thetas = []
    phis = []
    
    for j in range(N-1):
        for i in range(N-1, j, -1):
            a = U_copy[i-1, j]
            b = U_copy[i, j]
            
            mag_a = abs(a)
            mag_b = abs(b)
            r = np.sqrt(mag_a**2 + mag_b**2)
            
            # Direct formula from observed pattern
            theta = np.pi - 2 * np.arcsin(min(mag_b/r, 1.0))
            
            phase_diff = np.angle(b) - np.angle(a)
            phi = -phase_diff
            
            thetas.append(theta)
            phis.append(phi)
            
            # Apply rotation
            cos_val = mag_a/r
            sin_val = mag_b/r
            rot = np.array([
                [cos_val, -sin_val * np.exp(-1j * phase_diff)],
                [sin_val * np.exp(1j * phase_diff), cos_val]
            ])
            U_copy[i-1:i+1, j:] = rot.conj().T @ U_copy[i-1:i+1, j:]
    
    return list(zip(thetas, phis)), np.angle(np.diag(U_copy)).tolist()

# Test with the known working case
from src.architectures.mzi_block import MZIBlock
device = 'cuda' if torch.cuda.is_available() else 'cpu'

theta_test = np.pi/3
phi_test = np.pi/4

mzi = MZIBlock(init_theta=theta_test, init_phi=phi_test, trainable=False, device=device)
U = mzi.get_transfer_matrix().detach().cpu().numpy()

phases, diag = direct_decomposition(torch.from_numpy(U))
print(f"Recovered: θ={phases[0][0]:.3f}, φ={phases[0][1]:.3f}")
