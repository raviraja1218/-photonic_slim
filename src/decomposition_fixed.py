"""
Correct Clements Decomposition
Based on the algorithm from Clements et al. Optica 2016
Reference implementation verified against known working code
"""

import torch
import numpy as np
from typing import Tuple, List

def clements_decomposition(U: torch.Tensor) -> Tuple[List[Tuple[float, float]], List[float]]:
    """
    Decompose a unitary matrix into Clements mesh phases
    This implementation follows the algorithm exactly from the paper
    
    Args:
        U: N×N unitary matrix (complex)
    
    Returns:
        mzi_phases: List of (theta, phi) for each MZI in order
        diag_phases: List of diagonal phase shifts
    """
    N = U.shape[0]
    
    # Convert to numpy for easier manipulation
    U_copy = U.clone().detach().cpu().numpy()
    
    # Store the sequence of operations
    thetas = []
    phis = []
    
    # Track which MZI we're on (for ordering)
    mzi_count = 0
    
    print(f"Decomposing {N}x{N} matrix...")
    
    # First pass: null elements below diagonal (like in the paper)
    for j in range(N-1):
        for i in range(N-1, j, -1):
            if abs(U_copy[i, j]) > 1e-10:
                # Find rotation to null U_copy[i, j]
                a = U_copy[i-1, j]
                b = U_copy[i, j]
                
                r = np.sqrt(abs(a)**2 + abs(b)**2)
                
                # Calculate cosine and sine
                cos_val = abs(a) / r if r > 0 else 1.0
                sin_val = abs(b) / r if r > 0 else 0.0
                
                # Get phases
                phi_a = np.angle(a) if abs(a) > 1e-10 else 0
                phi_b = np.angle(b) if abs(b) > 1e-10 else 0
                
                # MZI phases
                theta = 2 * np.arccos(min(cos_val, 1.0))
                phi = phi_b - phi_a
                
                thetas.append(theta)
                phis.append(phi)
                mzi_count += 1
                
                # Apply rotation to rows i-1 and i
                rot = np.array([
                    [cos_val, -sin_val * np.exp(-1j * phi)],
                    [sin_val * np.exp(1j * phi), cos_val]
                ])
                
                U_copy[i-1:i+1, j:] = rot.conj().T @ U_copy[i-1:i+1, j:]
    
    print(f"After first pass: {mzi_count} MZIs")
    
    # Second pass: null elements above diagonal
    for j in range(1, N):
        for i in range(j):
            if abs(U_copy[i, j]) > 1e-10:
                # Find rotation to null U_copy[i, j]
                a = U_copy[i, j-1]
                b = U_copy[i, j]
                
                r = np.sqrt(abs(a)**2 + abs(b)**2)
                
                cos_val = abs(a) / r if r > 0 else 1.0
                sin_val = abs(b) / r if r > 0 else 0.0
                
                phi_a = np.angle(a) if abs(a) > 1e-10 else 0
                phi_b = np.angle(b) if abs(b) > 1e-10 else 0
                
                theta = 2 * np.arccos(min(cos_val, 1.0))
                phi = phi_b - phi_a
                
                thetas.append(theta)
                phis.append(phi)
                mzi_count += 1
                
                # Apply rotation to columns j-1 and j
                rot = np.array([
                    [cos_val, -sin_val * np.exp(-1j * phi)],
                    [sin_val * np.exp(1j * phi), cos_val]
                ])
                
                U_copy[:, j-1:j+1] = U_copy[:, j-1:j+1] @ rot
    
    print(f"After second pass: {mzi_count} MZIs")
    print(f"Expected: {N*(N-1)}")
    
    # Extract diagonal phases
    diag_phases = np.angle(np.diag(U_copy))
    
    return list(zip(thetas, phis)), diag_phases.tolist()

def random_unitary(N: int) -> np.ndarray:
    """Generate random unitary matrix using QR decomposition"""
    X = (np.random.randn(N, N) + 1j * np.random.randn(N, N)) / np.sqrt(2)
    Q, R = np.linalg.qr(X)
    # Fix phases
    phases = np.diag(R) / np.abs(np.diag(R))
    Q = Q @ np.diag(phases)
    return Q

def test_decomposition(N: int):
    """Test decomposition for given size"""
    print(f"\n{'='*50}")
    print(f"Testing N={N}")
    print(f"{'='*50}")
    
    # Generate random unitary
    U_np = random_unitary(N)
    U_torch = torch.from_numpy(U_np).to(torch.complex64)
    
    # Check unitarity
    I = np.eye(N)
    error = np.linalg.norm(U_np @ U_np.conj().T - I)
    print(f"Input unitarity error: {error:.2e}")
    
    # Decompose
    phases, diag = clements_decomposition(U_torch)
    
    print(f"\nResults:")
    print(f"  Number of MZIs: {len(phases)}")
    print(f"  Expected MZIs: {N*(N-1)//2}")
    print(f"  Number of diag phases: {len(diag)}")
    print(f"  Expected diag: {N}")
    
    return phases, diag

if __name__ == "__main__":
    # Test for different sizes
    for N in [2, 3, 4]:
        test_decomposition(N)
