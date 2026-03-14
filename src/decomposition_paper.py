"""
Clements Decomposition - Direct from Clements et al. Optica 2016
https://doi.org/10.1364/OPTICA.3.001460
"""

import torch
import numpy as np
from typing import Tuple, List

def clements_decomposition(U: torch.Tensor) -> Tuple[List[Tuple[float, float]], List[float]]:
    """
    Exact implementation of Clements decomposition algorithm
    """
    N = U.shape[0]
    U_copy = U.clone().detach().cpu().numpy()
    
    # Store MZI parameters in the order they appear in the mesh
    thetas = []
    phis = []
    
    print(f"\n{'='*60}")
    print(f"Clements Decomposition for N={N}")
    print(f"{'='*60}")
    
    # Create working matrix
    V = U_copy.copy()
    
    # Track which elements have been nulled
    nulled = np.zeros((N, N), dtype=bool)
    
    # ============================================
    # First pass: null elements below diagonal
    # Moving from bottom to top, left to right
    # ============================================
    print("\n--- Phase 1: Nulling below diagonal ---")
    for j in range(N-1):
        for i in range(N-1, j, -1):
            if abs(V[i, j]) > 1e-12:
                # Get the two elements to mix
                a = V[i-1, j]
                b = V[i, j]
                
                # Calculate rotation to null b
                mag_a = abs(a)
                mag_b = abs(b)
                
                if mag_b < 1e-12:
                    continue
                    
                # Calculate theta from magnitudes
                # In Clements, theta = 2 * atan(|b|/|a|)
                theta = 2 * np.arctan2(mag_b, mag_a)
                
                # Calculate phi from phase difference
                phase_a = np.angle(a) if mag_a > 1e-12 else 0
                phase_b = np.angle(b) if mag_b > 1e-12 else 0
                
                # In Clements, phi = phase_b - phase_a
                phi = phase_b - phase_a
                
                # Normalize phi
                phi = np.arctan2(np.sin(phi), np.cos(phi))
                
                thetas.append(theta)
                phis.append(phi)
                
                # Apply rotation to rows i-1 and i
                # This is a Givens rotation
                cos_val = mag_a / np.sqrt(mag_a**2 + mag_b**2)
                sin_val = mag_b / np.sqrt(mag_a**2 + mag_b**2)
                
                # Create rotation matrix
                rot = np.array([
                    [cos_val, -sin_val * np.exp(-1j * phase_a)],
                    [sin_val * np.exp(1j * phase_a), cos_val]
                ])
                
                # Apply to rows
                V[i-1:i+1, j:] = rot.conj().T @ V[i-1:i+1, j:]
                
                print(f"  Nulled ({i},{j}): θ={theta:.3f}, φ={phi:.3f}")
                nulled[i, j] = True
    
    # ============================================
    # Second pass: null elements above diagonal
    # Moving from top to bottom, left to right
    # ============================================
    print("\n--- Phase 2: Nulling above diagonal ---")
    for j in range(1, N):
        for i in range(j):
            if abs(V[i, j]) > 1e-12:
                a = V[i, j-1]
                b = V[i, j]
                
                mag_a = abs(a)
                mag_b = abs(b)
                
                if mag_b < 1e-12:
                    continue
                
                theta = 2 * np.arctan2(mag_b, mag_a)
                
                phase_a = np.angle(a) if mag_a > 1e-12 else 0
                phase_b = np.angle(b) if mag_b > 1e-12 else 0
                phi = phase_b - phase_a
                phi = np.arctan2(np.sin(phi), np.cos(phi))
                
                thetas.append(theta)
                phis.append(phi)
                
                cos_val = mag_a / np.sqrt(mag_a**2 + mag_b**2)
                sin_val = mag_b / np.sqrt(mag_a**2 + mag_b**2)
                
                rot = np.array([
                    [cos_val, -sin_val * np.exp(-1j * phase_a)],
                    [sin_val * np.exp(1j * phase_a), cos_val]
                ])
                
                # Apply to columns
                V[:, j-1:j+1] = V[:, j-1:j+1] @ rot
                
                print(f"  Nulled ({i},{j}): θ={theta:.3f}, φ={phi:.3f}")
                nulled[i, j] = True
    
    # Extract diagonal phases
    diag_phases = np.angle(np.diag(V))
    
    print(f"\n{'='*60}")
    print(f"Total MZIs: {len(thetas)}")
    print(f"Expected: {N*(N-1)//2}")
    print(f"{'='*60}")
    
    return list(zip(thetas, phis)), diag_phases.tolist()

def test_decomposition(N=4):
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
    
    print(f"Target matrix condition: {np.linalg.cond(U_target):.2e}")
    
    # Decompose
    mzi_phases, diag = clements_decomposition(torch.from_numpy(U_target))
    
    # Reconstruct
    mesh = ClementsMesh(N, trainable=False, device=device)
    mesh.set_phases(mzi_phases, diag)
    U_recon = mesh.get_transfer_matrix().cpu().numpy()
    
    # Compute fidelity
    overlap = np.trace(U_target.conj().T @ U_recon)
    F = abs(overlap) / N
    
    # Compute difference
    diff = np.linalg.norm(U_target - U_recon, 'fro')
    
    print(f"\nResults:")
    print(f"  Fidelity: {F:.8f}")
    print(f"  Frobenius error: {diff:.2e}")
    
    # Check if unitary
    I = np.eye(N)
    unitarity = np.linalg.norm(U_recon @ U_recon.conj().T - I)
    print(f"  Reconstructed unitarity: {unitarity:.2e}")
    
    return F

if __name__ == "__main__":
    # Test for different sizes
    for N in [2, 3, 4, 5]:
        test_decomposition(N)
