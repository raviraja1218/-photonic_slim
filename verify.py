"""
Simple verification with known phases
"""

import torch
import numpy as np
from src.architectures.clements_mesh import ClementsMesh

def test_known_phases():
    """Test with known phase values"""
    print("Testing with known phase values")
    print("="*60)
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # Test for N=2 with known phases
    theta_test = np.pi/3  # 60 degrees
    phi_test = np.pi/4    # 45 degrees
    
    # Create mesh with these phases
    mesh = ClementsMesh(2, trainable=False, device=device)
    mesh.set_phases([(theta_test, phi_test)], [0.0, 0.0])
    
    # Get the matrix
    U = mesh.get_transfer_matrix().cpu().numpy()
    
    print(f"Phases used: θ={theta_test:.3f}, φ={phi_test:.3f}")
    print("\nResulting matrix:")
    print(np.round(U, 3))
    
    # Verify it's unitary
    I = np.eye(2)
    unitarity = np.linalg.norm(U @ U.conj().T - I)
    print(f"\nUnitarity check: {unitarity:.2e}")
    
    # Now try to recover phases from this matrix
    print("\n" + "="*60)
    print("Now recovering phases from this matrix")
    print("="*60)
    
    from src.decomposition import clements_decomposition
    phases, diag = clements_decomposition(torch.from_numpy(U))
    
    if len(phases) > 0:
        theta_rec, phi_rec = phases[0]
        print(f"Recovered phases: θ={theta_rec:.3f}, φ={phi_rec:.3f}")
        
        error_theta = abs(theta_rec - theta_test)
        error_phi = abs(phi_rec - phi_test)
        print(f"θ error: {error_theta:.3f}")
        print(f"φ error: {error_phi:.3f}")
        
        if error_theta < 0.01 and error_phi < 0.01:
            print("✅ Phases recovered correctly!")
        else:
            print("❌ Phase recovery failed")

if __name__ == "__main__":
    test_known_phases()
