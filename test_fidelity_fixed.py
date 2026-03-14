"""
Test fidelity with fixed decomposition
"""

import torch
import numpy as np
from src.architectures.clements_mesh import ClementsMesh
from src.decomposition import clements_decomposition

def random_unitary(N):
    """Generate random unitary matrix"""
    X = (np.random.randn(N, N) + 1j * np.random.randn(N, N)) / np.sqrt(2)
    Q, R = np.linalg.qr(X)
    phases = np.diag(R) / (np.abs(np.diag(R)) + 1e-10)
    return Q @ np.diag(phases)

def test_size(N):
    """Test for given size"""
    print(f"\n{'='*60}")
    print(f"Testing N={N}")
    print(f"{'='*60}")
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # Generate random unitary
    U_target = random_unitary(N)
    
    # Check unitarity
    I = np.eye(N)
    unitarity = np.linalg.norm(U_target @ U_target.conj().T - I)
    print(f"Target unitarity: {unitarity:.2e}")
    
    # Decompose
    phases, diag = clements_decomposition(torch.from_numpy(U_target))
    print(f"Decomposed into {len(phases)} MZIs")
    
    # Reconstruct
    mesh = ClementsMesh(N, trainable=False, device=device)
    mesh.set_phases(phases, diag)
    U_recon = mesh.get_transfer_matrix().cpu().numpy()
    
    # Check reconstructed unitarity
    recon_unitarity = np.linalg.norm(U_recon @ U_recon.conj().T - I)
    print(f"Reconstructed unitarity: {recon_unitarity:.2e}")
    
    # Compute fidelity
    overlap = np.trace(U_target.conj().T @ U_recon)
    F = abs(overlap) / N
    print(f"Fidelity: {F:.8f}")
    
    return F

# Test for different sizes
for N in [2, 3, 4]:
    test_size(N)
