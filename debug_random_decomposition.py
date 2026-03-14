"""
Debug why random matrix decomposition has low fidelity
"""

import torch
import numpy as np
from src.architectures.clements_mesh import ClementsMesh
from src.decomposition import clements_decomposition

def random_unitary(N):
    """Generate random unitary matrix"""
    X = (np.random.randn(N, N) + 1j * np.random.randn(N, N)) / np.sqrt(2)
    Q, R = np.linalg.qr(X)
    phases = np.diag(R) / np.abs(np.diag(R))
    return Q @ np.diag(phases)

def test_single_case(N=4):
    """Test a single random matrix and debug"""
    print(f"\n{'='*60}")
    print(f"Testing random {N}x{N} matrix")
    print(f"{'='*60}")
    
    # Generate random unitary
    U_target = random_unitary(N)
    
    # Check unitarity
    I = np.eye(N)
    unitarity = np.linalg.norm(U_target @ U_target.conj().T - I)
    print(f"Target unitarity error: {unitarity:.2e}")
    
    # Decompose
    phases, diag = clements_decomposition(torch.from_numpy(U_target))
    print(f"\nDecomposed into {len(phases)} MZIs")
    
    # Print first few phases
    print("\nFirst 5 MZI phases:")
    for i, (theta, phi) in enumerate(phases[:5]):
        print(f"  MZI {i}: θ={theta:.3f}, φ={phi:.3f}")
    
    # Reconstruct
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    mesh = ClementsMesh(N, trainable=False, device=device)
    mesh.set_phases(phases, diag)
    U_recon = mesh.get_transfer_matrix().cpu().numpy()
    
    # Check reconstructed unitarity
    recon_unitarity = np.linalg.norm(U_recon @ U_recon.conj().T - I)
    print(f"\nReconstructed unitarity error: {recon_unitarity:.2e}")
    
    # Compute fidelity
    overlap = np.trace(U_target.conj().T @ U_recon)
    F = abs(overlap) / N
    print(f"Fidelity: {F:.8f}")
    
    # Compare a few elements
    print("\nFirst 2x2 block comparison:")
    print("Target:")
    print(U_target[:2, :2])
    print("\nReconstructed:")
    print(U_recon[:2, :2])
    
    return F

if __name__ == "__main__":
    test_single_case(4)
