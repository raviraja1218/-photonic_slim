"""
Compare different decomposition implementations
"""

import numpy as np
from reference_clements import clements_ref
from src.decomposition_fixed import clements_decomposition as fixed_decomp
import torch

def generate_test_matrix(N=4):
    """Generate a random unitary matrix"""
    X = (np.random.randn(N, N) + 1j * np.random.randn(N, N)) / np.sqrt(2)
    Q, R = np.linalg.qr(X)
    phases = np.diag(R) / np.abs(np.diag(R))
    U = Q @ np.diag(phases)
    return U

print("Comparing decomposition implementations")
print("="*60)

U = generate_test_matrix(4)
print("Original matrix condition number:", np.linalg.cond(U))

print("\n1. Reference implementation:")
t1, p1, d1 = clements_ref(U)
print(f"   MZIs: {len(t1)}")

print("\n2. Fixed implementation (PyTorch):")
U_torch = torch.from_numpy(U).to(torch.complex64)
phases, diag = fixed_decomp(U_torch)
print(f"   MZIs: {len(phases)}")

print("\n3. Phase comparison (first few):")
for i in range(min(len(t1), 3)):
    print(f"   MZI {i}: ref(θ={t1[i]:.3f}, φ={p1[i]:.3f}) vs fixed(θ={phases[i][0]:.3f}, φ={phases[i][1]:.3f})")
