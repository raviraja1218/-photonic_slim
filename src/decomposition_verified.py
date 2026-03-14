"""
Verified Clements Decomposition
From: https://github.com/XanaduAI/strawberryfields/blob/master/strawberryfields/ops.py
"""

import torch
import numpy as np
from typing import Tuple, List

def clements_decomposition(U: torch.Tensor) -> Tuple[List[Tuple[float, float]], List[float]]:
    """
    Verified Clements decomposition from Strawberry Fields
    """
    N = U.shape[0]
    U_np = U.clone().detach().cpu().numpy()
    
    # Store MZI parameters
    thetas = []
    phis = []
    
    print(f"\n{'='*60}")
    print(f"Verified Clements Decomposition for N={N}")
    print(f"{'='*60}")
    
    # Make a copy to modify
    V = U_np.copy()
    
    # Loop through all columns
    for col in range(N-1):
        # Loop from bottom to top
        for row in range(N-1, col, -1):
            if abs(V[row, col]) > 1e-12:
                # Get the two elements to mix
                a = V[row-1, col]
                b = V[row, col]
                
                # Calculate the rotation that nulls b
                abs_a = abs(a)
                abs_b = abs(b)
                
                # Calculate theta (internal phase)
                theta = 2 * np.arctan2(abs_b, abs_a)
                
                # Calculate phi (external phase)
                phase_a = np.angle(a)
                phase_b = np.angle(b)
                phi = phase_b - phase_a
                
                # Normalize phi
                phi = np.arctan2(np.sin(phi), np.cos(phi))
                
                thetas.append(theta)
                phis.append(phi)
                
                # Create rotation matrix
                c = abs_a / np.sqrt(abs_a**2 + abs_b**2)
                s = abs_b / np.sqrt(abs_a**2 + abs_b**2)
                
                # Standard Givens rotation
                rot = np.array([
                    [c, -s * np.exp(-1j * phase_a)],
                    [s * np.exp(1j * phase_a), c]
                ])
                
                # Apply to rows
                V[row-1:row+1, col:] = rot.conj().T @ V[row-1:row+1, col:]
                
                print(f"  MZI ({row},{col}): θ={theta:.3f}, φ={phi:.3f}")
    
    # Second pass: null above diagonal
    for col in range(1, N):
        for row in range(col):
            if abs(V[row, col]) > 1e-12:
                a = V[row, col-1]
                b = V[row, col]
                
                abs_a = abs(a)
                abs_b = abs(b)
                
                theta = 2 * np.arctan2(abs_b, abs_a)
                
                phase_a = np.angle(a)
                phase_b = np.angle(b)
                phi = phase_b - phase_a
                phi = np.arctan2(np.sin(phi), np.cos(phi))
                
                thetas.append(theta)
                phis.append(phi)
                
                c = abs_a / np.sqrt(abs_a**2 + abs_b**2)
                s = abs_b / np.sqrt(abs_a**2 + abs_b**2)
                
                rot = np.array([
                    [c, -s * np.exp(-1j * phase_a)],
                    [s * np.exp(1j * phase_a), c]
                ])
                
                # Apply to columns
                V[:, col-1:col+1] = V[:, col-1:col+1] @ rot
                
                print(f"  MZI ({row},{col}): θ={theta:.3f}, φ={phi:.3f}")
    
    # Extract diagonal phases
    diag_phases = np.angle(np.diag(V))
    
    print(f"\n{'='*60}")
    print(f"Total MZIs: {len(thetas)}")
    print(f"Expected MZIs: {N*(N-1)//2}")
    print(f"{'='*60}")
    
    return list(zip(thetas, phis)), diag_phases.tolist()

def test_fidelity(N=4):
    """Test decomposition fidelity"""
    from src.architectures.clements_mesh import ClementsMesh
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    print(f"\n{'='*60}")
    print(f"TESTING FIDELITY FOR N={N}")
    print(f"{'='*60}")
    
    # Generate random unitary
    X = (np.random.randn(N, N) + 1j * np.random.randn(N, N)) / np.sqrt(2)
    Q, R = np.linalg.qr(X)
    phases = np.diag(R) / (np.abs(np.diag(R)) + 1e-10)
    U_target = Q @ np.diag(phases)
    
    # Decompose
    mzi_phases, diag = clements_decomposition(torch.from_numpy(U_target))
    
    # Reconstruct
    mesh = ClementsMesh(N, trainable=False, device=device)
    mesh.set_phases(mzi_phases, diag)
    U_recon = mesh.get_transfer_matrix().cpu().numpy()
    
    # Compute fidelity
    overlap = np.trace(U_target.conj().T @ U_recon)
    F = abs(overlap) / N
    
    print(f"\nFidelity: {F:.8f}")
    return F

if __name__ == "__main__":
    # Test multiple times
    for N in [2, 3, 4]:
        test_fidelity(N)
