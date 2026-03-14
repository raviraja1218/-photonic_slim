"""
Clements Decomposition - Correct phase pairing
Use row operation phases for physical MZIs
"""

import torch
import numpy as np
from typing import Tuple, List

def clements_decomposition(U: torch.Tensor) -> Tuple[List[Tuple[float, float]], List[float]]:
    """
    Decompose any unitary matrix
    Physical MZIs get theta from row ops, phi from row ops
    """
    N = U.shape[0]
    U_copy = U.clone().detach().cpu().numpy()
    
    row_thetas = []
    row_phis = []
    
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
                
                row_thetas.append(theta)
                row_phis.append(phi)
                
                # Apply rotation to null (i,j)
                cos_val = mag_a / r
                sin_val = mag_b / r
                phase_a = np.angle(a) if mag_a > 1e-10 else 0
                
                rot = np.array([
                    [cos_val, sin_val * np.exp(1j * phase_a)],
                    [-sin_val * np.exp(-1j * phase_a), cos_val]
                ])
                
                work[i-1:i+1, j:] = rot @ work[i-1:i+1, j:]
    
    # SECOND PASS: Null elements above diagonal (column operations)
    # We don't store these phases - they're handled by the same MZIs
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
    
    print(f"Row operations: {len(row_thetas)}")
    print(f"Physical MZIs: {len(row_thetas)}")
    print(f"Expected MZIs: {N*(N-1)//2}")
    
    return list(zip(row_thetas, row_phis)), diag_phases.tolist()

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
    
    print(f"Recovered {len(phases)} MZIs")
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
        print(f"Mean fidelity: {mean_f:.8f}")

if __name__ == "__main__":
    test_single()
    test_random()
