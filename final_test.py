"""
Final test of complete pipeline
"""

import torch
import numpy as np
from src.architectures.clements_mesh import ClementsMesh
from src.decomposition import clements_decomposition
import matplotlib.pyplot as plt

def test_full_pipeline(N, device='cuda'):
    """Test full decomposition-reconstruction pipeline"""
    print(f"\n{'='*60}")
    print(f"Testing N={N}")
    print(f"{'='*60}")
    
    # Generate random unitary
    X = (np.random.randn(N, N) + 1j * np.random.randn(N, N)) / np.sqrt(2)
    Q, R = np.linalg.qr(X)
    phases = np.diag(R) / (np.abs(np.diag(R)) + 1e-10)
    U_target = Q @ np.diag(phases)
    
    # Check unitarity
    I = np.eye(N)
    unitarity_error = np.linalg.norm(U_target @ U_target.conj().T - I)
    print(f"Target unitarity: {unitarity_error:.2e}")
    
    # Decompose
    mzi_phases, diag_phases = clements_decomposition(torch.from_numpy(U_target))
    print(f"Decomposed into {len(mzi_phases)} MZIs")
    
    # Reconstruct
    mesh = ClementsMesh(N, trainable=False, device=device)
    mesh.set_phases(mzi_phases, diag_phases)
    U_recon = mesh.get_transfer_matrix().cpu().numpy()
    
    # Check reconstructed unitarity
    recon_unitarity = np.linalg.norm(U_recon @ U_recon.conj().T - I)
    print(f"Reconstructed unitarity: {recon_unitarity:.2e}")
    
    # Compute fidelity
    overlap = np.trace(U_target.conj().T @ U_recon)
    F = abs(overlap) / N
    print(f"Fidelity: {F:.8f}")
    
    # Max difference
    max_diff = np.max(np.abs(U_target - U_recon))
    print(f"Max difference: {max_diff:.2e}")
    
    if F > 0.9999:
        print("✅ PASSED")
        return True
    else:
        print("❌ FAILED")
        return False

def test_multiple_sizes():
    """Test multiple matrix sizes"""
    results = {}
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    for N in [2, 3, 4, 5]:
        results[N] = test_full_pipeline(N, device)
    
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    for N, passed in results.items():
        status = "✅" if passed else "❌"
        print(f"N={N}: {status}")

if __name__ == "__main__":
    test_multiple_sizes()
