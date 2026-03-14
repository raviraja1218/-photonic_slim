"""
Test full cycle: generate random unitary -> decompose -> reconstruct -> verify fidelity
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
from src.architectures.clements_mesh import ClementsMesh
from src.decomposition_corrected import clements_decomposition, random_unitary

def fidelity(U1, U2):
    """Compute fidelity between two unitary matrices"""
    U1 = torch.from_numpy(U1).to(torch.complex64)
    U2 = torch.from_numpy(U2).to(torch.complex64)
    overlap = torch.trace(U1.conj().T @ U2)
    return (torch.abs(overlap) / U1.shape[0]).item()

def test_size(N, device='cuda'):
    """Test decomposition and reconstruction for given size"""
    print(f"\n{'='*60}")
    print(f"Testing N={N} on {device}")
    print(f"{'='*60}")
    
    # Generate random unitary
    U_target = random_unitary(N)
    
    # Decompose
    phases, diag = clements_decomposition(torch.from_numpy(U_target))
    print(f"\nDecomposed into {len(phases)} MZIs")
    
    # Create mesh and set phases
    mesh = ClementsMesh(N, trainable=False, device=device)
    mesh.set_phases(phases, diag)
    
    # Get reconstructed matrix
    U_reconstructed = mesh.get_transfer_matrix().cpu().numpy()
    
    # Compute fidelity
    F = fidelity(U_target, U_reconstructed)
    print(f"Reconstruction fidelity: {F:.8f}")
    
    # Check unitarity of reconstructed
    I = np.eye(N)
    unitarity_error = np.linalg.norm(U_reconstructed @ U_reconstructed.conj().T - I)
    print(f"Reconstructed unitarity error: {unitarity_error:.2e}")
    
    # Compute max difference
    max_diff = np.max(np.abs(U_target - U_reconstructed))
    print(f"Max element difference: {max_diff:.2e}")
    
    if F > 0.9999:
        print("✅ PASSED")
    else:
        print("❌ FAILED")
    
    return F, unitarity_error, max_diff

def plot_fidelity_vs_size():
    """Plot fidelity for different sizes"""
    sizes = [2, 3, 4, 5, 6, 7, 8]
    fidelities = []
    
    for N in sizes:
        F, _, _ = test_size(N)
        fidelities.append(F)
    
    plt.figure(figsize=(10, 6))
    plt.plot(sizes, fidelities, 'bo-', linewidth=2, markersize=8)
    plt.axhline(y=0.9999, color='r', linestyle='--', label='Target (0.9999)')
    plt.xlabel('Matrix Size N')
    plt.ylabel('Reconstruction Fidelity')
    plt.title('Clements Decomposition: Fidelity vs Matrix Size')
    plt.yscale('log')
    plt.ylim([0.9, 1.0001])
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.savefig('figures/phase1/fidelity_vs_size.png', dpi=300, bbox_inches='tight')
    plt.show()

if __name__ == "__main__":
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # Test individual sizes
    test_size(2, device)
    test_size(3, device)
    test_size(4, device)
    test_size(8, device)
    
    # Plot scaling
    plot_fidelity_vs_size()
