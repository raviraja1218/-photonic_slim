"""
Test correct Clements implementation
"""

import torch
import numpy as np
from src.architectures.clements_mesh_correct import ClementsMeshCorrect
from src.decomposition_paper import clements_decomposition

def test_fidelity(N=4):
    """Test decomposition fidelity with correct mesh"""
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    print(f"\n{'='*60}")
    print(f"TESTING CORRECT CLEMENTS MESH - N={N}")
    print(f"{'='*60}")
    
    # Generate random unitary
    X = (np.random.randn(N, N) + 1j * np.random.randn(N, N)) / np.sqrt(2)
    Q, R = np.linalg.qr(X)
    phases = np.diag(R) / (np.abs(np.diag(R)) + 1e-10)
    U_target = Q @ np.diag(phases)
    
    print(f"Target matrix condition: {np.linalg.cond(U_target):.2e}")
    
    # Decompose
    mzi_phases, diag = clements_decomposition(torch.from_numpy(U_target))
    
    print(f"\nGenerated {len(mzi_phases)} MZIs for mesh")
    
    # Reconstruct with correct mesh
    mesh = ClementsMeshCorrect(N, trainable=False, device=device)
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
    
    # Check unitarity
    I = np.eye(N)
    unitarity = np.linalg.norm(U_recon @ U_recon.conj().T - I)
    print(f"  Reconstructed unitarity: {unitarity:.2e}")
    
    return F

if __name__ == "__main__":
    # Test for different sizes
    for N in [2, 3, 4]:
        test_fidelity(N)
