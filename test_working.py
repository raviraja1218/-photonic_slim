"""
Test all working components together
"""

import torch
import numpy as np
from src.architectures.mzi_block import MZIBlock
from src.architectures.clements_mesh import ClementsMesh

def mzi_matrix(theta, phi):
    """Generate MZI matrix directly for testing"""
    cos_half = np.cos(theta/2)
    sin_half = np.sin(theta/2)
    exp_phi = np.exp(1j * phi)
    
    return np.array([
        [cos_half, -1j * sin_half],
        [-1j * sin_half * exp_phi, cos_half * exp_phi]
    ])

def test_single_mzi():
    """Test single MZI"""
    print("\n" + "="*60)
    print("Test 1: Single MZI")
    print("="*60)
    
    theta_test = np.pi/3
    phi_test = np.pi/4
    
    # Create MZI
    U_target = mzi_matrix(theta_test, phi_test)
    
    print(f"Target phases: θ={theta_test:.3f}, φ={phi_test:.3f}")
    print("\nTarget matrix:")
    print(np.round(U_target, 4))
    
    # Create mesh with these phases
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    mesh = ClementsMesh(2, trainable=False, device=device)
    mesh.set_phases([(theta_test, phi_test)], [0.0, 0.0])
    
    # Get reconstructed matrix
    U_recon = mesh.get_transfer_matrix().cpu().numpy()
    
    print("\nReconstructed matrix:")
    print(np.round(U_recon, 4))
    
    # Fidelity
    overlap = np.trace(U_target.conj().T @ U_recon)
    F = abs(overlap) / 2
    print(f"\nFidelity: {F:.8f}")
    
    return F

def test_random_decomposition():
    """Test decomposition and reconstruction"""
    print("\n" + "="*60)
    print("Test 2: Random Decomposition")
    print("="*60)
    
    # Import decomposition
    from src.decomposition_final import clements_decomposition
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    for N in [2, 3, 4]:
        print(f"\nTesting N={N}")
        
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
        
        # Fidelity
        overlap = np.trace(U_target.conj().T @ U_recon)
        F = abs(overlap) / N
        print(f"  Fidelity: {F:.8f}")

if __name__ == "__main__":
    # Test 1: Direct mesh with known phases
    f1 = test_single_mzi()
    
    # Test 2: Decomposition of random matrices
    test_random_decomposition()
