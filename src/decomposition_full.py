"""
Full Clements Decomposition - Two-pass algorithm for random matrices
"""

import torch
import numpy as np
from typing import Tuple, List

def clements_decomposition(U: torch.Tensor) -> Tuple[List[Tuple[float, float]], List[float]]:
    """
    Decompose any unitary matrix using two-pass Clements algorithm
    """
    N = U.shape[0]
    U_copy = U.clone().detach().cpu().numpy()
    
    thetas = []
    phis = []
    
    print(f"\nDecomposing {N}x{N} matrix...")
    
    # Create working copy
    work = U_copy.copy()
    
    # FIRST PASS: Null elements below diagonal (row operations)
    for j in range(N-1):
        for i in range(N-1, j, -1):
            if abs(work[i, j]) > 1e-10:
                a = work[i-1, j]
                b = work[i, j]
                
                mag_a = abs(a)
                mag_b = abs(b)
                r = np.sqrt(mag_a**2 + mag_b**2)
                
                if r < 1e-10:
                    continue
                
                # Calculate theta
                theta = 2 * np.arctan2(mag_b, mag_a)
                
                # Calculate phi from bottom element
                phase_b = np.angle(b) if mag_b > 1e-10 else 0
                phi = phase_b + np.pi/2
                phi = np.arctan2(np.sin(phi), np.cos(phi))
                
                thetas.append(theta)
                phis.append(phi)
                
                # Apply rotation
                cos_val = mag_a / r
                sin_val = mag_b / r
                phase_a = np.angle(a) if mag_a > 1e-10 else 0
                
                rot = np.array([
                    [cos_val, sin_val * np.exp(1j * phase_a)],
                    [-sin_val * np.exp(-1j * phase_a), cos_val]
                ])
                
                work[i-1:i+1, j:] = rot @ work[i-1:i+1, j:]
    
    # SECOND PASS: Null elements above diagonal (column operations)
    for j in range(1, N):
        for i in range(j):
            if abs(work[i, j]) > 1e-10:
                a = work[i, j-1]
                b = work[i, j]
                
                mag_a = abs(a)
                mag_b = abs(b)
                r = np.sqrt(mag_a**2 + mag_b**2)
                
                if r < 1e-10:
                    continue
                
                theta = 2 * np.arctan2(mag_b, mag_a)
                
                phase_b = np.angle(b) if mag_b > 1e-10 else 0
                phi = phase_b + np.pi/2
                phi = np.arctan2(np.sin(phi), np.cos(phi))
                
                thetas.append(theta)
                phis.append(phi)
                
                cos_val = mag_a / r
                sin_val = mag_b / r
                phase_a = np.angle(a) if mag_a > 1e-10 else 0
                
                rot = np.array([
                    [cos_val, sin_val * np.exp(1j * phase_a)],
                    [-sin_val * np.exp(-1j * phase_a), cos_val]
                ])
                
                work[:, j-1:j+1] = work[:, j-1:j+1] @ rot.T
    
    # Extract diagonal phases
    diag_phases = np.angle(np.diag(work))
    
    # For the mesh, we need to interleave row and column operations
    # Take first half for mesh (simplified approach)
    expected_mzis = N * (N - 1) // 2
    if len(thetas) > expected_mzis:
        thetas = thetas[:expected_mzis]
        phis = phis[:expected_mzis]
    
    print(f"Total operations: {len(thetas)}")
    print(f"Expected MZIs: {expected_mzis}")
    
    return list(zip(thetas, phis)), diag_phases.tolist()

def test_single():
    """Test single MZI"""
    print("\n" + "="*60)
    print("Testing single MZI")
    print("="*60)
    
    theta_test = np.pi/3
    phi_test = np.pi/4
    
    from src.architectures.mzi_block import MZIBlock
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    mzi = MZIBlock(init_theta=theta_test, init_phi=phi_test, trainable=False, device=device)
    U_target = mzi.get_transfer_matrix().detach().cpu().numpy()
    
    print(f"Target phases: θ={theta_test:.3f}, φ={phi_test:.3f}")
    
    phases, diag = clements_decomposition(torch.from_numpy(U_target))
    
    if len(phases) > 0:
        theta_rec, phi_rec = phases[0]
        print(f"Recovered phases: θ={theta_rec:.3f}, φ={phi_rec:.3f}")
        
        mzi_rec = MZIBlock(init_theta=theta_rec, init_phi=phi_rec, trainable=False, device=device)
        U_recon = mzi_rec.get_transfer_matrix().detach().cpu().numpy()
        
        overlap = np.trace(U_target.conj().T @ U_recon)
        F = abs(overlap) / 2
        print(f"Fidelity: {F:.8f}")
        return F
    return 0

def test_random():
    """Test random matrices"""
    print("\n" + "="*60)
    print("Testing random matrices")
    print("="*60)
    
    from src.architectures.clements_mesh import ClementsMesh
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    results = {}
    for N in [2, 3, 4]:
        print(f"\nTesting N={N}")
        fidelities = []
        
        for trial in range(5):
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
            fidelities.append(F)
            print(f"  Trial {trial+1}: F={F:.8f}")
        
        mean_f = np.mean(fidelities)
        results[N] = mean_f
        print(f"Mean fidelity for N={N}: {mean_f:.8f}")
    
    return results

if __name__ == "__main__":
    print("="*60)
    print("FULL CLEMENTS DECOMPOSITION VALIDATION")
    print("="*60)
    
    f1 = test_single()
    results = test_random()
    
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    print(f"Single MZI: {'✅' if f1 > 0.9999 else '❌'} F={f1:.8f}")
    for N, mean_f in results.items():
        status = "✅" if mean_f > 0.99 else "⚠️"
        print(f"N={N} Random: {status} Mean F={mean_f:.8f}")
    print("="*60)
