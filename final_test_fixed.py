"""
Final test of complete pipeline with correct phases
"""

import torch
import numpy as np
from src.architectures.clements_mesh import ClementsMesh
from src.decomposition import clements_decomposition

def test_single_mzi_recovery():
    """Test single MZI recovery"""
    print("\n" + "="*60)
    print("TEST: Single MZI Recovery")
    print("="*60)
    
    from src.architectures.mzi_block import MZIBlock
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # Test with known phases
    theta_test = np.pi/3  # 60°
    phi_test = np.pi/4    # 45°
    
    print(f"Setting MZI with θ={theta_test:.3f}, φ={phi_test:.3f}")
    
    mzi = MZIBlock(init_theta=theta_test, init_phi=phi_test, trainable=False, device=device)
    U_target = mzi.get_transfer_matrix().detach().cpu().numpy()
    
    # Decompose
    phases, diag = clements_decomposition(torch.from_numpy(U_target))
    
    if len(phases) > 0:
        theta_rec, phi_rec = phases[0]
        print(f"Recovered phases: θ={theta_rec:.3f}, φ={phi_rec:.3f}")
        
        # Reconstruct using mesh
        mesh = ClementsMesh(2, trainable=False, device=device)
        mesh.set_phases(phases, diag)
        U_recon = mesh.get_transfer_matrix().detach().cpu().numpy()
        
        # Compute fidelity
        overlap = np.trace(U_target.conj().T @ U_recon)
        F = abs(overlap) / 2
        print(f"Reconstruction fidelity: {F:.8f}")
        
        if F > 0.9999:
            print("✅ Perfect reconstruction!")
        else:
            print("❌ Poor reconstruction")

def test_random_matrix(N, device='cuda'):
    """Test with random unitary matrix"""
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
    U_recon = mesh.get_transfer_matrix().detach().cpu().numpy()
    
    # Check reconstructed unitarity
    recon_unitarity = np.linalg.norm(U_recon @ U_recon.conj().T - I)
    print(f"Reconstructed unitarity: {recon_unitarity:.2e}")
    
    # Compute fidelity
    overlap = np.trace(U_target.conj().T @ U_recon)
    F = abs(overlap) / N
    print(f"Fidelity: {F:.8f}")
    
    if F > 0.9999:
        print("✅ PASSED")
        return True
    else:
        print("❌ FAILED")
        return False

if __name__ == "__main__":
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # Test single MZI first
    test_single_mzi_recovery()
    
    # Test random matrices
    for N in [2, 3, 4]:
        test_random_matrix(N, device)
