"""
Test full decomposition-reconstruction pipeline with fixed theta scaling
"""

import torch
import numpy as np
from src.architectures.clements_mesh import ClementsMesh
from src.decomposition import clements_decomposition, random_unitary

def test_reconstruction(N, device='cuda'):
    """Test full cycle for given size"""
    print(f"\n{'='*60}")
    print(f"Testing N={N}")
    print(f"{'='*60}")
    
    # Generate random unitary
    U_target = random_unitary(N)
    print(f"Generated random {N}x{N} unitary")
    
    # Check target unitarity
    I = np.eye(N)
    target_unitarity = np.linalg.norm(U_target @ U_target.conj().T - I)
    print(f"Target unitarity error: {target_unitarity:.2e}")
    
    # Decompose
    phases, diag = clements_decomposition(torch.from_numpy(U_target))
    print(f"\nDecomposed into {len(phases)} MZIs")
    
    # Create mesh and set phases
    mesh = ClementsMesh(N, trainable=False, device=device)
    mesh.set_phases(phases, diag)
    
    # Get reconstructed matrix
    U_reconstructed = mesh.get_transfer_matrix().cpu().numpy()
    
    # Check reconstructed unitarity
    rec_unitarity = np.linalg.norm(U_reconstructed @ U_reconstructed.conj().T - I)
    print(f"Reconstructed unitarity error: {rec_unitarity:.2e}")
    
    # Compute fidelity
    overlap = np.trace(U_target.conj().T @ U_reconstructed)
    F = abs(overlap) / N
    print(f"Reconstruction fidelity: {F:.8f}")
    
    # Max difference
    max_diff = np.max(np.abs(U_target - U_reconstructed))
    print(f"Max element difference: {max_diff:.2e}")
    
    if F > 0.9999:
        print("✅ PASSED - High fidelity reconstruction")
    elif F > 0.99:
        print("⚠️ ACCEPTABLE - Good but not perfect")
    else:
        print("❌ FAILED - Poor reconstruction")
    
    return F

def test_single_mzi_reconstruction():
    """Test with a known single MZI"""
    print("\n" + "="*60)
    print("TEST: Single MZI Reconstruction")
    print("="*60)
    
    # Create known MZI
    theta_test = np.pi/3  # 60 degrees
    phi_test = np.pi/4    # 45 degrees
    
    BS = (1/np.sqrt(2)) * np.array([[1, 1j], [1j, 1]])
    P_theta = np.diag([np.exp(1j*theta_test), 1])
    P_phi = np.diag([np.exp(1j*phi_test), 1])
    U_target = BS @ P_theta @ BS @ P_phi
    
    print(f"Target phases: θ={theta_test:.3f}, φ={phi_test:.3f}")
    
    # Decompose
    phases, diag = clements_decomposition(torch.from_numpy(U_target))
    
    if len(phases) > 0:
        theta_rec, phi_rec = phases[0]
        print(f"Recovered phases: θ={theta_rec:.3f}, φ={phi_rec:.3f}")
        
        # Reconstruct
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        mesh = ClementsMesh(2, trainable=False, device=device)
        mesh.set_phases(phases, diag)
        U_recon = mesh.get_transfer_matrix().cpu().numpy()
        
        # Compute fidelity
        overlap = np.trace(U_target.conj().T @ U_recon)
        F = abs(overlap) / 2
        print(f"\nReconstruction fidelity: {F:.8f}")
        
        if F > 0.9999:
            print("✅ Perfect reconstruction!")
        else:
            print("❌ Poor reconstruction")
        
        return F

if __name__ == "__main__":
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    # Test single MZI first
    test_single_mzi_reconstruction()
    
    # Test various sizes
    for N in [2, 3, 4]:
        test_reconstruction(N, device)
