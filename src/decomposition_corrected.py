"""
Correct Clements Decomposition
Single-pass algorithm that produces exactly N*(N-1)/2 MZIs
"""

import torch
import numpy as np
from typing import Tuple, List

def clements_decomposition(U: torch.Tensor) -> Tuple[List[Tuple[float, float]], List[float]]:
    """
    Decompose a unitary matrix into Clements mesh phases
    Single-pass algorithm producing exactly N*(N-1)/2 MZIs
    
    Args:
        U: N×N unitary matrix (complex)
    
    Returns:
        mzi_phases: List of (theta, phi) for each MZI (length N*(N-1)/2)
        diag_phases: List of diagonal phase shifts (length N)
    """
    N = U.shape[0]
    
    # Convert to numpy for manipulation
    U_copy = U.clone().detach().cpu().numpy()
    
    # Store phases
    thetas = []
    phis = []
    
    print(f"\nDecomposing {N}x{N} matrix...")
    
    # Single pass: null elements below diagonal
    for j in range(N-1):
        for i in range(N-1, j, -1):
            if abs(U_copy[i, j]) > 1e-10:
                # Get the two elements to mix
                a = U_copy[i-1, j]
                b = U_copy[i, j]
                
                # Calculate rotation parameters
                r = np.sqrt(abs(a)**2 + abs(b)**2)
                if r < 1e-10:
                    continue
                
                # Cosine and sine from magnitudes
                cos_val = abs(a) / r
                sin_val = abs(b) / r
                
                # Phases
                phi_a = np.angle(a) if abs(a) > 1e-10 else 0
                phi_b = np.angle(b) if abs(b) > 1e-10 else 0
                
                # MZI phases
                theta = 2 * np.arccos(min(cos_val, 1.0))
                phi = phi_b - phi_a
                
                thetas.append(theta)
                phis.append(phi)
                
                # Apply rotation to rows i-1 and i
                # This nulls U_copy[i, j]
                rot = np.array([
                    [cos_val, -sin_val * np.exp(-1j * phi)],
                    [sin_val * np.exp(1j * phi), cos_val]
                ])
                
                # Apply from left to rows
                U_copy[i-1:i+1, j:] = rot.conj().T @ U_copy[i-1:i+1, j:]
                
                print(f"  Nulled ({i},{j}): θ={theta:.3f}, φ={phi:.3f}")
    
    # Extract diagonal phases
    diag_phases = np.angle(np.diag(U_copy))
    
    print(f"\nTotal MZIs: {len(thetas)}")
    print(f"Expected: {N*(N-1)//2}")
    
    return list(zip(thetas, phis)), diag_phases.tolist()

def random_unitary(N: int) -> np.ndarray:
    """Generate random unitary matrix"""
    X = (np.random.randn(N, N) + 1j * np.random.randn(N, N)) / np.sqrt(2)
    Q, R = np.linalg.qr(X)
    # Fix phases
    phases = np.diag(R) / (np.abs(np.diag(R)) + 1e-10)
    Q = Q @ np.diag(phases)
    return Q

def test_decomposition(N: int):
    """Test decomposition for given size"""
    print(f"\n{'='*60}")
    print(f"Testing N={N}")
    print(f"{'='*60}")
    
    # Generate random unitary
    U = random_unitary(N)
    
    # Check unitarity
    I = np.eye(N)
    error = np.linalg.norm(U @ U.conj().T - I)
    print(f"Input unitarity error: {error:.2e}")
    
    # Decompose
    phases, diag = clements_decomposition(torch.from_numpy(U))
    
    print(f"\nResults:")
    print(f"  Number of MZIs: {len(phases)}")
    print(f"  Expected MZIs: {N*(N-1)//2}")
    print(f"  Number of diag phases: {len(diag)}")
    print(f"  Expected diag: {N}")
    
    return phases, diag

if __name__ == "__main__":
    for N in [2, 3, 4, 8]:
        test_decomposition(N)
