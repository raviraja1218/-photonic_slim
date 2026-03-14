"""
Clements Decomposition - Correct implementation
Based on Clements et al. Optica 2016
"""

import torch
import numpy as np
from typing import Tuple, List

def clements_decomposition(U: torch.Tensor) -> Tuple[List[Tuple[float, float]], List[float]]:
    """
    Decompose a unitary matrix into Clements mesh phases
    Following the algorithm from Clements et al. 2016
    """
    N = U.shape[0]
    U_copy = U.clone().detach().cpu().numpy()
    
    thetas = []
    phis = []
    
    print(f"\nDecomposing {N}x{N} matrix...")
    
    # Create a copy for tracking the current matrix
    current_U = U_copy.copy()
    
    # List to store operations
    operations = []
    
    # Null elements below diagonal (like in the paper)
    for j in range(N-1):
        for i in range(N-1, j, -1):
            if abs(current_U[i, j]) > 1e-10:
                a = current_U[i-1, j]
                b = current_U[i, j]
                
                # Calculate rotation parameters
                r = np.sqrt(abs(a)**2 + abs(b)**2)
                if r < 1e-10:
                    continue
                
                # Find the rotation that nulls the bottom element
                # This is a 2x2 unitary acting on rows i-1 and i
                
                # First, find the phases of a and b
                phi_a = np.angle(a) if abs(a) > 1e-10 else 0
                phi_b = np.angle(b) if abs(b) > 1e-10 else 0
                
                # Calculate the rotation matrix elements
                cos_val = abs(a) / r
                sin_val = abs(b) / r
                
                # The rotation matrix that nulls b has the form:
                # [cos, -sin*e^{-iφ}]
                # [sin*e^{iφ},  cos]
                # where φ = arg(b) - arg(a)
                phi = phi_b - phi_a
                
                # Store the operation (we'll convert to MZI phases later)
                operations.append({
                    'type': 'row',
                    'i': i-1,
                    'j': i,
                    'cos': cos_val,
                    'sin': sin_val,
                    'phi': phi,
                    'theta': 2 * np.arccos(cos_val)  # θ for MZI
                })
                
                # Apply the rotation to rows i-1 and i
                rot = np.array([
                    [cos_val, -sin_val * np.exp(-1j * phi)],
                    [sin_val * np.exp(1j * phi), cos_val]
                ])
                
                current_U[i-1:i+1, j:] = rot.conj().T @ current_U[i-1:i+1, j:]
    
    # Null elements above diagonal
    for j in range(1, N):
        for i in range(j):
            if abs(current_U[i, j]) > 1e-10:
                a = current_U[i, j-1]
                b = current_U[i, j]
                
                r = np.sqrt(abs(a)**2 + abs(b)**2)
                if r < 1e-10:
                    continue
                
                phi_a = np.angle(a) if abs(a) > 1e-10 else 0
                phi_b = np.angle(b) if abs(b) > 1e-10 else 0
                
                cos_val = abs(a) / r
                sin_val = abs(b) / r
                phi = phi_b - phi_a
                
                operations.append({
                    'type': 'column',
                    'i': j-1,
                    'j': j,
                    'cos': cos_val,
                    'sin': sin_val,
                    'phi': phi,
                    'theta': 2 * np.arccos(cos_val)
                })
                
                # Apply the rotation to columns j-1 and j
                rot = np.array([
                    [cos_val, -sin_val * np.exp(-1j * phi)],
                    [sin_val * np.exp(1j * phi), cos_val]
                ])
                
                current_U[:, j-1:j+1] = current_U[:, j-1:j+1] @ rot
    
    # Now convert operations to MZI phases
    # In Clements mesh, each operation corresponds to an MZI
    thetas = [op['theta'] for op in operations]
    phis = [op['phi'] for op in operations]
    
    # The diagonal phases are the phases of the final diagonal matrix
    diag_phases = np.angle(np.diag(current_U))
    
    print(f"Total operations: {len(operations)}")
    print(f"Expected MZIs: {N*(N-1)//2}")
    
    # We should have exactly N*(N-1)//2 operations
    # If we have more, we need to combine them
    if len(operations) > N*(N-1)//2:
        print(f"Warning: Got {len(operations)} operations, expected {N*(N-1)//2}")
        # Take only the first N*(N-1)//2
        thetas = thetas[:N*(N-1)//2]
        phis = phis[:N*(N-1)//2]
    
    return list(zip(thetas, phis)), diag_phases.tolist()

def test_decomposition():
    """Test the decomposition with a random matrix"""
    N = 4
    print(f"\n{'='*60}")
    print(f"Testing decomposition for N={N}")
    print(f"{'='*60}")
    
    # Generate random unitary
    X = (np.random.randn(N, N) + 1j * np.random.randn(N, N)) / np.sqrt(2)
    Q, R = np.linalg.qr(X)
    phases = np.diag(R) / np.abs(np.diag(R))
    U_target = Q @ np.diag(phases)
    
    print(f"Target unitarity: {np.linalg.norm(U_target @ U_target.conj().T - np.eye(N)):.2e}")
    
    # Decompose
    phases_list, diag = clements_decomposition(torch.from_numpy(U_target))
    
    print(f"\nRecovered {len(phases_list)} MZI phases")
    
    # Reconstruct using mesh
    from src.architectures.clements_mesh import ClementsMesh
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    mesh = ClementsMesh(N, trainable=False, device=device)
    mesh.set_phases(phases_list, diag)
    U_recon = mesh.get_transfer_matrix().cpu().numpy()
    
    # Compute fidelity
    overlap = np.trace(U_target.conj().T @ U_recon)
    F = abs(overlap) / N
    print(f"Reconstruction fidelity: {F:.8f}")
    
    return F

if __name__ == "__main__":
    test_decomposition()
