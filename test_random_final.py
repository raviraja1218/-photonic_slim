"""
Test final decomposition with random matrices
"""

import torch
import numpy as np
from src.architectures.clements_mesh import ClementsMesh
from src.decomposition_final import clements_decomposition

def random_unitary(N):
    """Generate random unitary matrix"""
    X = (np.random.randn(N, N) + 1j * np.random.randn(N, N)) / np.sqrt(2)
    Q, R = np.linalg.qr(X)
    phases = np.diag(R) / (np.abs(np.diag(R)) + 1e-10)
    return Q @ np.diag(phases)

def test_size(N, trials=5):
    """Test for given size"""
    print(f"\n{'='*60}")
    print(f"Testing N={N} with {trials} random matrices")
    print(f"{'='*60}")
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    fidelities = []
    
    for trial in range(trials):
        # Generate random unitary
        U_target = random_unitary(N)
        
        # Decompose
        phases, diag = clements_decomposition(torch.from_numpy(U_target))
        
        # Reconstruct
        mesh = ClementsMesh(N, trainable=False, device=device)
        mesh.set_phases(phases, diag)
        U_recon = mesh.get_transfer_matrix().cpu().numpy()
        
        # Fidelity
        overlap = np.trace(U_target.conj().T @ U_recon)
        F = abs(overlap) / N
        fidelities.append(F)
    
    print(f"\nResults:")
    print(f"  Mean: {np.mean(fidelities):.8f}")
    print(f"  Min: {np.min(fidelities):.8f}")
    print(f"  Max: {np.max(fidelities):.8f}")
    
    return fidelities

# Test different sizes
for N in [2, 3, 4]:
    test_size(N)
