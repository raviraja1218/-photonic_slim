"""
Complete diagnostic of the decomposition-reconstruction pipeline
"""

import torch
import numpy as np
from src.architectures.clements_mesh import ClementsMesh
from src.decomposition_corrected import clements_decomposition

def test_single_mzi():
    """Test with a single MZI matrix"""
    print("\n" + "="*60)
    print("TEST 1: Single MZI (2x2)")
    print("="*60)
    
    # Create known MZI
    theta = np.pi/3
    phi = np.pi/4
    
    BS = (1/np.sqrt(2)) * np.array([[1, 1j], [1j, 1]])
    P_theta = np.diag([np.exp(1j*theta), 1])
    P_phi = np.diag([np.exp(1j*phi), 1])
    U_target = BS @ P_theta @ BS @ P_phi
    
    print(f"Target phases: θ={theta:.3f}, φ={phi:.3f}")
    
    # Decompose
    phases, diag = clements_decomposition(torch.from_numpy(U_target))
    theta_rec, phi_rec = phases[0]
    print(f"Recovered phases: θ={theta_rec:.3f}, φ={phi_rec:.3f}")
    
    # Reconstruct
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    mesh = ClementsMesh(2, trainable=False, device=device)
    mesh.set_phases(phases, diag)
    U_recon = mesh.get_transfer_matrix().cpu().numpy()
    
    # Compare matrices
    print("\nTarget matrix:")
    print(np.round(U_target, 3))
    print("\nReconstructed matrix:")
    print(np.round(U_recon, 3))
    
    diff = U_target - U_recon
    print(f"\nMax difference: {np.max(np.abs(diff)):.2e}")
    
    overlap = np.trace(U_target.conj().T @ U_recon)
    F = abs(overlap) / 2
    print(f"Fidelity: {F:.8f}")

def test_random_2x2():
    """Test with random 2x2 unitary"""
    print("\n" + "="*60)
    print("TEST 2: Random 2x2 Unitary")
    print("="*60)
    
    # Generate random 2x2 unitary
    X = (np.random.randn(2, 2) + 1j*np.random.randn(2, 2))/np.sqrt(2)
    Q, R = np.linalg.qr(X)
    phases = np.diag(R) / np.abs(np.diag(R))
    U_target = Q @ np.diag(phases)
    
    print("Random unitary generated")
    
    # Decompose
    phases_list, diag = clements_decomposition(torch.from_numpy(U_target))
    print(f"Decomposed into {len(phases_list)} MZIs")
    
    # Reconstruct
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    mesh = ClementsMesh(2, trainable=False, device=device)
    mesh.set_phases(phases_list, diag)
    U_recon = mesh.get_transfer_matrix().cpu().numpy()
    
    # Compare
    overlap = np.trace(U_target.conj().T @ U_recon)
    F = abs(overlap) / 2
    print(f"Fidelity: {F:.8f}")
    
    if F > 0.9999:
        print("✅ Perfect reconstruction!")
    else:
        print("❌ Poor reconstruction")

def test_matrix_properties():
    """Test if matrices are unitary"""
    print("\n" + "="*60)
    print("TEST 3: Matrix Properties")
    print("="*60)
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    for N in [2, 3, 4]:
        mesh = ClementsMesh(N, trainable=False, device=device)
        U = mesh.get_transfer_matrix().cpu().numpy()
        
        I = np.eye(N)
        unitarity = np.linalg.norm(U @ U.conj().T - I)
        print(f"N={N}: Mesh unitarity error = {unitarity:.2e}")

if __name__ == "__main__":
    test_single_mzi()
    test_random_2x2()
    test_matrix_properties()
