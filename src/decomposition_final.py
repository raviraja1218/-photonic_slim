"""
Clements Decomposition - Proper pairing of row and column operations
Each physical MZI combines one row and one column operation
"""

import torch
import numpy as np
from typing import Tuple, List

def clements_decomposition(U: torch.Tensor) -> Tuple[List[Tuple[float, float]], List[float]]:
    """
    Decompose unitary matrix into exactly N*(N-1)/2 MZIs
    """
    N = U.shape[0]
    U_np = U.clone().detach().cpu().numpy()
    
    # Store row and column operations separately
    row_ops = []  # (theta, phi) for nulling below diagonal
    col_ops = []  # (theta, phi) for nulling above diagonal
    
    print(f"\n{'='*60}")
    print(f"Clements Decomposition for N={N}")
    print(f"{'='*60}")
    
    V = U_np.copy()
    
    # ============================================
    # First pass: null below diagonal (row operations)
    # ============================================
    print("\n--- Row operations ---")
    for j in range(N-1):
        for i in range(N-1, j, -1):
            if abs(V[i, j]) > 1e-12:
                a = V[i-1, j]
                b = V[i, j]
                
                abs_a = abs(a)
                abs_b = abs(b)
                
                # Calculate theta
                theta = 2 * np.arctan2(abs_b, abs_a)
                
                # Calculate phi from bottom element
                phase_b = np.angle(b) if abs_b > 1e-12 else 0
                phi = phase_b + np.pi/2
                phi = np.arctan2(np.sin(phi), np.cos(phi))
                
                row_ops.append((theta, phi))
                
                # Apply rotation
                c = abs_a / np.sqrt(abs_a**2 + abs_b**2)
                s = abs_b / np.sqrt(abs_a**2 + abs_b**2)
                phase_a = np.angle(a) if abs_a > 1e-12 else 0
                
                rot = np.array([
                    [c, s * np.exp(1j * phase_a)],
                    [-s * np.exp(-1j * phase_a), c]
                ])
                
                V[i-1:i+1, j:] = rot @ V[i-1:i+1, j:]
                
                print(f"  Row op ({i},{j}): θ={theta:.3f}, φ={phi:.3f}")
    
    # ============================================
    # Second pass: null above diagonal (column operations)
    # ============================================
    print("\n--- Column operations ---")
    for j in range(1, N):
        for i in range(j):
            if abs(V[i, j]) > 1e-12:
                a = V[i, j-1]
                b = V[i, j]
                
                abs_a = abs(a)
                abs_b = abs(b)
                
                theta = 2 * np.arctan2(abs_b, abs_a)
                
                phase_b = np.angle(b) if abs_b > 1e-12 else 0
                phi = phase_b + np.pi/2
                phi = np.arctan2(np.sin(phi), np.cos(phi))
                
                col_ops.append((theta, phi))
                
                c = abs_a / np.sqrt(abs_a**2 + abs_b**2)
                s = abs_b / np.sqrt(abs_a**2 + abs_b**2)
                phase_a = np.angle(a) if abs_a > 1e-12 else 0
                
                rot = np.array([
                    [c, s * np.exp(1j * phase_a)],
                    [-s * np.exp(-1j * phase_a), c]
                ])
                
                V[:, j-1:j+1] = V[:, j-1:j+1] @ rot.T
                
                print(f"  Col op ({i},{j}): θ={theta:.3f}, φ={phi:.3f}")
    
    # ============================================
    # Combine row and column operations into physical MZIs
    # Each physical MZI gets:
    # - theta from row operation (determines splitting)
    # - phi from column operation (determines phase)
    # ============================================
    thetas = []
    phis = []
    
    expected = N * (N - 1) // 2
    
    # Pair row and column operations in order
    for i in range(min(len(row_ops), len(col_ops))):
        if i < expected:
            # Take theta from row op, phi from col op
            thetas.append(row_ops[i][0])
            phis.append(col_ops[i][1])
    
    # If we don't have enough, pad with zeros
    while len(thetas) < expected:
        thetas.append(0.0)
        phis.append(0.0)
    
    # Extract diagonal phases
    diag_phases = np.angle(np.diag(V))
    
    print(f"\n{'='*60}")
    print(f"Row operations: {len(row_ops)}")
    print(f"Column operations: {len(col_ops)}")
    print(f"Physical MZIs: {len(thetas)}")
    print(f"Expected MZIs: {expected}")
    print(f"{'='*60}")
    
    return list(zip(thetas, phis)), diag_phases.tolist()

def test_fidelity(N=4, trials=5):
    """Test decomposition fidelity"""
    from src.architectures.clements_mesh import ClementsMesh
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    print(f"\n{'='*60}")
    print(f"TESTING FIDELITY FOR N={N} ({trials} trials)")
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
        print(f"  Trial {t+1}: F={F:.8f}")
    
    mean_f = np.mean(fidelities)
    print(f"\nMean fidelity: {mean_f:.8f}")
    return mean_f

if __name__ == "__main__":
    # Test for different sizes
    for N in [2, 3, 4]:
        test_fidelity(N, trials=3)
