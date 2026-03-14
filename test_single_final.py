"""
Test single MZI with fixed block
"""

import torch
import numpy as np
from src.architectures.mzi_block import MZIBlock
from src.decomposition_final import clements_decomposition

def test_single():
    print("\n" + "="*60)
    print("Testing single MZI")
    print("="*60)
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    theta_test = np.pi/3
    phi_test = np.pi/4
    
    # Create MZI with these phases
    mzi = MZIBlock(init_theta=theta_test, init_phi=phi_test, trainable=False, device=device)
    U_target = mzi.get_transfer_matrix().detach().cpu().numpy()
    
    print(f"Target phases: θ={theta_test:.3f}, φ={phi_test:.3f}")
    print("\nTarget matrix:")
    print(U_target)
    
    # Decompose
    phases, diag = clements_decomposition(torch.from_numpy(U_target))
    
    if len(phases) > 0:
        theta_rec, phi_rec = phases[0]
        print(f"\nRecovered phases: θ={theta_rec:.3f}, φ={phi_rec:.3f}")
        
        # Reconstruct using same MZI block
        mzi_rec = MZIBlock(init_theta=theta_rec, init_phi=phi_rec, trainable=False, device=device)
        U_recon = mzi_rec.get_transfer_matrix().detach().cpu().numpy()
        
        print("\nReconstructed matrix:")
        print(U_recon)
        
        # Compute fidelity
        overlap = np.trace(U_target.conj().T @ U_recon)
        F = abs(overlap) / 2
        print(f"\nFidelity: {F:.8f}")
        
        if F > 0.9999:
            print("✅ Perfect!")
        else:
            print("❌ Failed")

if __name__ == "__main__":
    test_single()
