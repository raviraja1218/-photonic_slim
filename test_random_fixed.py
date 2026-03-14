"""
Test random matrices with fixed mesh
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

print("="*60)
print("Testing random matrices with fixed mesh")
print("="*60)

device = 'cuda' if torch.cuda.is_available() else 'cpu'

for N in [2, 3, 4]:
    print(f"\nTesting N={N}")
    print("-"*40)
    
    fidelities = []
    for trial in range(5):
        # Generate random unitary
        U_target = random_unitary(N)
        
        # Decompose
        mzi_phases, diag = clements_decomposition(torch.from_numpy(U_target))
        
        # Reconstruct with mesh
        mesh = ClementsMesh(N, trainable=False, device=device)
        mesh.set_phases(mzi_phases, diag)
        U_recon = mesh.get_transfer_matrix().cpu().numpy()
        
        # Compute fidelity
        overlap = np.trace(U_target.conj().T @ U_recon)
        F = abs(overlap) / N
        fidelities.append(F)
        print(f"  Trial {trial+1}: F = {F:.8f}")
    
    mean_f = np.mean(fidelities)
    print(f"\nMean fidelity: {mean_f:.8f}")
    print(f"Min fidelity: {np.min(fidelities):.8f}")
    print(f"Max fidelity: {np.max(fidelities):.8f}")

print("\n" + "="*60)
print("Test complete")
print("="*60)
