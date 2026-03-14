"""
Test with a simple known matrix - a single MZI
"""

import torch
import numpy as np
from src.architectures.clements_mesh import ClementsMesh
from src.decomposition_corrected import clements_decomposition

def test_single_mzi():
    """Test with a matrix that should be exactly one MZI"""
    
    # Create a single MZI manually with known phases
    theta_test = np.pi/3  # 60 degrees
    phi_test = np.pi/4    # 45 degrees
    
    # Build the MZI matrix manually
    BS = (1/np.sqrt(2)) * np.array([[1, 1j], [1j, 1]])
    P_theta = np.diag([np.exp(1j*theta_test), 1])
    P_phi = np.diag([np.exp(1j*phi_test), 1])
    U_target = BS @ P_theta @ BS @ P_phi
    
    print("Target matrix (single MZI):")
    print(f"  Used θ={theta_test:.3f}, φ={phi_test:.3f}")
    print(f"  Matrix shape: {U_target.shape}")
    
    # Decompose
    phases, diag = clements_decomposition(torch.from_numpy(U_target))
    print(f"\nDecomposed into {len(phases)} MZIs")
    
    if len(phases) > 0:
        theta_rec, phi_rec = phases[0]
        print(f"Recovered phases: θ={theta_rec:.3f}, φ={phi_rec:.3f}")
        
        # Check if phases match
        theta_error = abs(theta_rec - theta_test)
        phi_error = abs(phi_rec - phi_test)
        print(f"θ error: {theta_error:.3f}")
        print(f"φ error: {phi_error:.3f}")
        
        if theta_error < 0.1 and phi_error < 0.1:
            print("✅ Phases match!")
        else:
            print("❌ Phases don't match")
    
    # Reconstruct with mesh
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
    test_single_mzi()
