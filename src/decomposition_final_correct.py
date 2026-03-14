"""
Clements Decomposition - Correct interleaving of row and column operations
"""

import torch
import numpy as np
from typing import Tuple, List

def clements_decomposition(U: torch.Tensor) -> Tuple[List[Tuple[float, float]], List[float]]:
    """
    Decompose unitary matrix with correct Clements ordering
    """
    N = U.shape[0]
    U_copy = U.clone().detach().cpu().numpy()
    
    # Store all operations with their positions
    operations = []  # Each operation: (type, i, j, theta, phi)
    
    print(f"\n{'='*60}")
    print(f"Clements Decomposition for N={N}")
    print(f"{'='*60}")
    
    V = U_copy.copy()
    
    # ============================================
    # Collect all operations in order
    # ============================================
    
    # First pass: row operations (null below diagonal)
    print("\n--- Row operations ---")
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
                
                # Store operation
                operations.append(('row', i-1, i, theta, phi))
                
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
    
    # Second pass: column operations (null above diagonal)
    print("\n--- Column operations ---")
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
                
                operations.append(('col', i, i+1, theta, phi))
                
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
    # Convert operations to MZI parameters
    # In Clements mesh, each physical MZI corresponds to:
    # - One row operation (for theta)
    # - One column operation (for phi)
    # ============================================
    thetas = []
    phis = []
    
    # Take first N*(N-1)/2 operations for the mesh
    expected = N * (N - 1) // 2
    
    # Interleave row and column operations
    row_idx = 0
    col_idx = 0
    row_ops = [op for op in operations if op[0] == 'row']
    col_ops = [op for op in operations if op[0] == 'col']
    
    # In Clements, we use theta from row ops and phi from col ops
    for i in range(expected):
        if i < len(row_ops) and i < len(col_ops):
            thetas.append(row_ops[i][3])
            phis.append(col_ops[i][4])
    
    # Extract diagonal phases
    diag_phases = np.angle(np.diag(V))
    
    print(f"\n{'='*60}")
    print(f"Total operations: {len(operations)}")
    print(f"Row operations: {len(row_ops)}")
    print(f"Column operations: {len(col_ops)}")
    print(f"Physical MZIs: {len(thetas)}")
    print(f"Expected MZIs: {expected}")
    print(f"{'='*60}")
    
    return list(zip(thetas, phis)), diag_phases.tolist()

def test_decomposition(N=4):
    """Test decomposition fidelity"""
    from src.architectures.clements_mesh import ClementsMesh
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    print(f"\n{'='*60}")
    print(f"TESTING FIDELITY FOR N={N}")
    print(f"{'='*60}")
    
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
    
    print(f"\nFidelity: {F:.8f}")
    return F

if __name__ == "__main__":
    # Test for different sizes
    for N in [2, 3, 4]:
        test_decomposition(N)
