"""
Test with a simple known matrix - a single MZI
"""

import torch
import numpy as np
from src.architectures.clements_mesh import ClementsMesh
from src.decomposition_clements import clements_decomposition

def test_single_mzi():
    """Test with a matrix that should be exactly one MZI"""
    print("\n" + "="*60)
    print("Testing with a single MZI matrix")
    print("="*60)
    
    # Create a single MZI matrix with known phases
    theta_test = np.pi/3  # 60 degrees
    phi_test = np.pi/4    # 45 degrees
    
    # Build the MZI matrix: T = [[cos(θ/2)e^{iφ}, -i sin(θ/2)e^{iφ}],
    #                            [-i sin(θ/2), cos(θ/2)]]
    cos_half = np.cos(theta_test/2)
    sin_half = np.sin(theta_test/2)
    exp_phi = np.exp(1j * phi_test)
    
    U_target = np.array([
        [cos_half * exp_phi, -1j * sin_half * exp_phi],
        [-1j * sin_half, cos_half]
    ])
    
    print(f"Target phases: θ={theta_test:.3f}, φ={phi_test:.3f}")
    print("\nTarget matrix:")
    print(U_target)
    
    # Decompose
    phases, diag = clements_decomposition(torch.from_numpy(U_target))
    
    if len(phases) > 0:
        theta_rec, phi_rec = phases[0]
        print(f"\nRecovered phases: θ={theta_rec:.3f}, φ={phi_rec:.3f}")
        
        # Reconstruct
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        mesh = ClementsMesh(2, trainable=False, device=device)
        mesh.set_phases(phases, diag)
        U_recon = mesh.get_transfer_matrix().cpu().numpy()
        
        print("\nReconstructed matrix:")
        print(U_recon)
        
        # Compute fidelity
        overlap = np.trace(U_target.conj().T @ U_recon)
        F = abs(overlap) / 2
        print(f"\nFidelity: {F:.8f}")
        
        if F > 0.9999:
            print("✅ Perfect reconstruction!")
        else:
            print("❌ Poor reconstruction")

if __name__ == "__main__":
    test_single_mzi()
