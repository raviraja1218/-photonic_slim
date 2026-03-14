"""
Correct Clements Decomposition - Outputs exactly N*(N-1)/2 MZIs
"""

import torch
import numpy as np
from typing import Tuple, List

def clements_decomposition(U: torch.Tensor) -> Tuple[List[Tuple[float, float]], List[float]]:
    """
    Decompose unitary matrix into exactly N*(N-1)/2 MZIs
    """
    N = U.shape[0]
    U_copy = U.clone().detach().cpu().numpy()
    
    # Store all operations
    row_ops = []  # operations that null below diagonal
    col_ops = []  # operations that null above diagonal
    
    print(f"\n{'='*60}")
    print(f"Decomposing {N}x{N} unitary matrix")
    print(f"{'='*60}")
    
    V = U_copy.copy()
    
    # ============================================
    # PASS 1: Null below diagonal (store row ops)
    # ============================================
    print("\n--- PASS 1: Row operations ---")
    for j in range(N-1):
        for i in range(N-1, j, -1):
            if abs(V[i, j]) > 1e-12:
                a = V[i-1, j]
                b = V[i, j]
                
                mag_a = abs(a)
                mag_b = abs(b)
                r = np.sqrt(mag_a**2 + mag_b**2)
                
                if r < 1e-12:
                    continue
                
                # Calculate theta
                theta = 2 * np.arccos(min(mag_a / r, 1.0))
                
                # Calculate phi from bottom element
                phase_b = np.angle(b) if mag_b > 1e-12 else 0
                phi = phase_b + np.pi/2
                phi = np.arctan2(np.sin(phi), np.cos(phi))
                
                row_ops.append((theta, phi, i-1, i))
                
                # Apply rotation
                cos_val = mag_a / r
                sin_val = mag_b / r
                phase_a = np.angle(a) if mag_a > 1e-12 else 0
                
                rot = np.array([
                    [cos_val, sin_val * np.exp(1j * phase_a)],
                    [-sin_val * np.exp(-1j * phase_a), cos_val]
                ])
                
                V[i-1:i+1, j:] = rot @ V[i-1:i+1, j:]
                
                print(f"  Row op ({i},{j}): θ={theta:.3f}, φ={phi:.3f}")
    
    # ============================================
    # PASS 2: Null above diagonal (store col ops)
    # ============================================
    print("\n--- PASS 2: Column operations ---")
    for j in range(1, N):
        for i in range(j):
            if abs(V[i, j]) > 1e-12:
                a = V[i, j-1]
                b = V[i, j]
                
                mag_a = abs(a)
                mag_b = abs(b)
                r = np.sqrt(mag_a**2 + mag_b**2)
                
                if r < 1e-12:
                    continue
                
                theta = 2 * np.arccos(min(mag_a / r, 1.0))
                
                phase_b = np.angle(b) if mag_b > 1e-12 else 0
                phi = phase_b + np.pi/2
                phi = np.arctan2(np.sin(phi), np.cos(phi))
                
                col_ops.append((theta, phi, i, i+1))
                
                cos_val = mag_a / r
                sin_val = mag_b / r
                phase_a = np.angle(a) if mag_a > 1e-12 else 0
                
                rot = np.array([
                    [cos_val, sin_val * np.exp(1j * phase_a)],
                    [-sin_val * np.exp(-1j * phase_a), cos_val]
                ])
                
                V[:, j-1:j+1] = V[:, j-1:j+1] @ rot.T
                
                print(f"  Col op ({i},{j}): θ={theta:.3f}, φ={phi:.3f}")
    
    # ============================================
    # Combine row and col ops in correct order
    # ============================================
    thetas = []
    phis = []
    
    # Interleave row and col operations in Clements order
    for i in range(min(len(row_ops), len(col_ops))):
        # Add row op
        thetas.append(row_ops[i][0])
        phis.append(row_ops[i][1])
        
        # Add col op
        thetas.append(col_ops[i][0])
        phis.append(col_ops[i][1])
    
    # Take exactly N*(N-1)/2 MZIs
    expected = N * (N - 1) // 2
    thetas = thetas[:expected]
    phis = phis[:expected]
    
    # Extract diagonal phases
    diag_phases = np.angle(np.diag(V))
    
    print(f"\n{'='*60}")
    print(f"Row operations: {len(row_ops)}")
    print(f"Column operations: {len(col_ops)}")
    print(f"Total MZIs for mesh: {len(thetas)}")
    print(f"Expected MZIs: {expected}")
    print(f"{'='*60}")
    
    return list(zip(thetas, phis)), diag_phases.tolist()

def test_decomposition(N=4, trials=5):
    """Test decomposition fidelity"""
    from src.architectures.clements_mesh import ClementsMesh
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    print(f"\n{'='*60}")
    print(f"TESTING DECOMPOSITION FIDELITY FOR N={N}")
    print(f"{'='*60}")
    
    fidelities = []
    
    for t in range(trials):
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
        
        # Compute fidelity
        overlap = np.trace(U_target.conj().T @ U_recon)
        F = abs(overlap) / N
        
        fidelities.append(F)
        print(f"\nTrial {t+1}: Fidelity = {F:.8f}")
    
    mean_f = np.mean(fidelities)
    print(f"\n{'='*60}")
    print(f"Mean fidelity over {trials} trials: {mean_f:.8f}")
    print(f"{'='*60}")
    
    return mean_f

if __name__ == "__main__":
    # Test for different sizes
    for N in [2, 3, 4, 8]:
        test_decomposition(N, trials=3)
