"""
Fidelity Validation - Final version with working decomposition
Tests random unitary matrices of various sizes
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import pandas as pd
import os
import json
from datetime import datetime
from src.architectures.clements_mesh import ClementsMesh
from src.decomposition import clements_decomposition

def random_haar_unitary(N, device='cpu'):
    """Generate random Haar-distributed unitary matrix"""
    X = (torch.randn(N, N, device=device) + 
         1j * torch.randn(N, N, device=device)) / np.sqrt(2)
    Q, R = torch.linalg.qr(X)
    D = torch.diag(R)
    phases = torch.conj(D / (torch.abs(D) + 1e-10))
    U = Q @ torch.diag(phases)
    return U

def fidelity(U_target, U_impl):
    """Compute fidelity between two unitary matrices"""
    overlap = torch.trace(U_target.conj().T @ U_impl)
    return torch.abs(overlap) / U_target.shape[0]

# Configuration
device = 'cuda' if torch.cuda.is_available() else 'cpu'
sizes = [2, 3, 4, 8]  # Test different sizes
num_matrices = 100  # Number of random matrices per size

print("="*60)
print("FIDELITY VALIDATION")
print("="*60)
print(f"Device: {device}")

all_results = {}

for N in sizes:
    print(f"\n{'='*40}")
    print(f"Testing N={N}")
    print(f"{'='*40}")
    
    fidelities = []
    errors = []
    
    # Create mesh
    mesh = ClementsMesh(N, trainable=False, device=device)
    
    for i in tqdm(range(num_matrices), desc=f"N={N}"):
        # Generate random unitary
        U_target = random_haar_unitary(N, device=device)
        
        # Decompose
        phases, diag = clements_decomposition(U_target.cpu())
        
        # Set phases
        mesh.set_phases(phases, diag)
        
        # Get implemented matrix
        U_impl = mesh.get_transfer_matrix()
        
        # Compute metrics
        F = fidelity(U_target, U_impl).item()
        err = torch.norm(U_target - U_impl, p='fro').item()
        
        fidelities.append(F)
        errors.append(err)
    
    # Statistics
    fidelities = np.array(fidelities)
    errors = np.array(errors)
    
    stats = {
        'mean_fidelity': float(np.mean(fidelities)),
        'median_fidelity': float(np.median(fidelities)),
        'std_fidelity': float(np.std(fidelities)),
        'min_fidelity': float(np.min(fidelities)),
        'max_fidelity': float(np.max(fidelities)),
        'mean_error': float(np.mean(errors)),
        'max_error': float(np.max(errors)),
        'fidelity_gt_9999': float(np.mean(fidelities > 0.9999)),
        'fidelity_gt_99999': float(np.mean(fidelities > 0.99999))
    }
    
    all_results[N] = stats
    
    print(f"\nResults for N={N}:")
    print(f"  Mean fidelity: {stats['mean_fidelity']:.8f}")
    print(f"  Min fidelity: {stats['min_fidelity']:.8f}")
    print(f"  Max error: {stats['max_error']:.2e}")
    print(f"  F > 0.9999: {stats['fidelity_gt_9999']*100:.2f}%")
    
    # Save individual results
    df = pd.DataFrame({
        'matrix_id': range(num_matrices),
        'fidelity': fidelities,
        'error': errors
    })
    df.to_csv(f'results/phase1/fidelity/Ph1_Fidelity_Log_N{N}_{num_matrices}runs.csv', index=False)
    
    # Plot histogram
    plt.figure(figsize=(10, 6))
    plt.hist(fidelities, bins=30, edgecolor='black', alpha=0.7)
    plt.axvline(0.9999, color='r', linestyle='--', label='0.9999')
    plt.axvline(0.99999, color='g', linestyle='--', label='0.99999')
    plt.xlabel('Fidelity')
    plt.ylabel('Count')
    plt.title(f'Fidelity Distribution (N={N}, {num_matrices} matrices)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(f'figures/phase1/Fig3_Fidelity_Histogram_N{N}.png', dpi=300)
    plt.close()

# Save overall results
with open('results/phase1/fidelity/Ph1_Fidelity_Stats_All.json', 'w') as f:
    json.dump(all_results, f, indent=2)

print("\n" + "="*60)
print("FIDELITY VALIDATION COMPLETE")
print("="*60)
for N, stats in all_results.items():
    print(f"N={N}: Mean F={stats['mean_fidelity']:.8f}, Min F={stats['min_fidelity']:.8f}")
