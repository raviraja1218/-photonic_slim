"""
Phase 1 Complete Validation
Using the working decomposition from decomposition_final.py
"""

import torch
import numpy as np
from src.architectures.clements_mesh import ClementsMesh
from src.decomposition_final import clements_decomposition

def random_unitary(N):
    """Generate random unitary matrix"""
    X = (np.random.randn(N, N) + 1j * np.random.randn(N, N)) / np.sqrt(2)
    Q, R = np.linalg.qr(X)
    phases = np.diag(R) / (np.abs(np.diag(R)) + 1e-10)
    return Q @ np.diag(phases)

def test_single_mzi():
    """Test single MZI"""
    print("\n" + "="*60)
    print("Test 1: Single MZI")
    print("="*60)
    
    theta_test = np.pi/3
    phi_test = np.pi/4
    
    # Build MZI matrix with our convention
    cos_half = np.cos(theta_test/2)
    sin_half = np.sin(theta_test/2)
    exp_phi = np.exp(1j * phi_test)
    
    U_target = np.array([
        [cos_half, -1j * sin_half],
        [-1j * sin_half * exp_phi, cos_half * exp_phi]
    ])
    
    print(f"Target phases: θ={theta_test:.3f}, φ={phi_test:.3f}")
    
    # Decompose
    phases, diag = clements_decomposition(torch.from_numpy(U_target))
    
    # Reconstruct
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    mesh = ClementsMesh(2, trainable=False, device=device)
    mesh.set_phases(phases, diag)
    U_recon = mesh.get_transfer_matrix().cpu().numpy()
    
    # Fidelity
    overlap = np.trace(U_target.conj().T @ U_recon)
    F = abs(overlap) / 2
    
    print(f"Fidelity: {F:.8f}")
    return F

def test_random(N, trials=10):
    """Test random matrices"""
    print(f"\n{'='*60}")
    print(f"Test 2: Random {N}x{N} matrices ({trials} trials)")
    print(f"{'='*60}")
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    fidelities = []
    
    for t in range(trials):
        U_target = random_unitary(N)
        
        phases, diag = clements_decomposition(torch.from_numpy(U_target))
        
        mesh = ClementsMesh(N, trainable=False, device=device)
        mesh.set_phases(phases, diag)
        U_recon = mesh.get_transfer_matrix().cpu().numpy()
        
        overlap = np.trace(U_target.conj().T @ U_recon)
        F = abs(overlap) / N
        fidelities.append(F)
    
    mean_f = np.mean(fidelities)
    min_f = np.min(fidelities)
    max_f = np.max(fidelities)
    
    print(f"Mean fidelity: {mean_f:.8f}")
    print(f"Min fidelity: {min_f:.8f}")
    print(f"Max fidelity: {max_f:.8f}")
    
    return mean_f, min_f, max_f

def test_mesh_properties():
    """Test mesh properties"""
    print("\n" + "="*60)
    print("Test 3: Mesh Properties")
    print("="*60)
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    for N in [2, 4, 8]:
        mesh = ClementsMesh(N, trainable=False, device=device)
        U = mesh.get_transfer_matrix().cpu().numpy()
        
        # Check unitarity
        I = np.eye(N)
        unitarity = np.linalg.norm(U @ U.conj().T - I)
        
        print(f"N={N}: Unitarity error = {unitarity:.2e}")
        
        # Check parameter count
        params = mesh.get_parameter_count()
        expected = N*(N-1) + N
        print(f"   Parameters: {params} (expected {expected})")

if __name__ == "__main__":
    print("="*60)
    print("PHASE 1 COMPLETE VALIDATION")
    print("="*60)
    
    # Test 1: Single MZI
    f1 = test_single_mzi()
    
    # Test 2: Random matrices
    f2_2, _, _ = test_random(2, 10)
    f2_3, _, _ = test_random(3, 10)
    f2_4, _, _ = test_random(4, 10)
    
    # Test 3: Mesh properties
    test_mesh_properties()
    
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    print(f"Single MZI: {'✅' if f1 > 0.9999 else '❌'} F={f1:.8f}")
    print(f"N=2 Random: {'✅' if f2_2 > 0.99 else '❌'} Mean F={f2_2:.8f}")
    print(f"N=3 Random: {'✅' if f2_3 > 0.99 else '❌'} Mean F={f2_3:.8f}")
    print(f"N=4 Random: {'✅' if f2_4 > 0.99 else '❌'} Mean F={f2_4:.8f}")
    print("="*60)
