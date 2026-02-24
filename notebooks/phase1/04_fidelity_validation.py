"""
Unitary Fidelity Validation
Tests the ability to implement arbitrary random unitary matrices
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import pandas as pd
import os
from src.architectures.clements_mesh import ClementsMesh
from src.decomposition import clements_decomposition, random_haar_unitary, fidelity, frobenius_error
import json
from datetime import datetime

# Set style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

# Create results directory
os.makedirs('results/phase1/fidelity', exist_ok=True)

# Configuration
N = 8  # Start with smaller size for testing
num_matrices = 100
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Using device: {device}")

# Storage
fidelities = []
errors = []

# Create mesh with device specified
mesh = ClementsMesh(N, trainable=False, device=device)
mesh = mesh.to(device)

# Progress bar
pbar = tqdm(range(num_matrices), desc="Testing random unitaries")

for i in pbar:
    try:
        # Generate random Haar unitary
        U_target = random_haar_unitary(N, device=device)
        
        # Decompose into phases (move to CPU for decomposition)
        mzi_phases, diag_phases = clements_decomposition(U_target.cpu())
        
        # Set mesh phases
        mesh.set_phases(mzi_phases, diag_phases)
        
        # Get implemented matrix
        U_impl = mesh.get_transfer_matrix()
        
        # Compute metrics
        F = fidelity(U_target, U_impl)
        err = frobenius_error(U_target, U_impl)
        
        fidelities.append(F.item())
        errors.append(err)
        
        # Update progress bar
        pbar.set_postfix({'F': f'{fidelities[-1]:.6f}', 'err': f'{errors[-1]:.2e}'})
    except Exception as e:
        print(f"Error on iteration {i}: {e}")
        continue

# Convert to numpy arrays
if len(fidelities) > 0:
    fidelities = np.array(fidelities)
    errors = np.array(errors)
    
    # Statistics
    stats = {
        'timestamp': datetime.now().isoformat(),
        'N': N,
        'num_matrices': len(fidelities),
        'mean_fidelity': float(np.mean(fidelities)),
        'median_fidelity': float(np.median(fidelities)),
        'std_fidelity': float(np.std(fidelities)),
        'min_fidelity': float(np.min(fidelities)),
        'max_fidelity': float(np.max(fidelities)),
        'mean_error': float(np.mean(errors)),
        'median_error': float(np.median(errors)),
        'max_error': float(np.max(errors)),
        'fidelity_gt_9999': float(np.mean(fidelities > 0.9999)),
        'fidelity_gt_99999': float(np.mean(fidelities > 0.99999))
    }
    
    print("\n" + "="*60)
    print("FIDELITY STATISTICS")
    print("="*60)
    print(f"Mean fidelity:     {stats['mean_fidelity']:.8f}")
    print(f"Median fidelity:   {stats['median_fidelity']:.8f}")
    print(f"Std fidelity:      {stats['std_fidelity']:.2e}")
    print(f"Min fidelity:      {stats['min_fidelity']:.8f}")
    print(f"Max fidelity:      {stats['max_fidelity']:.8f}")
    print(f"Mean error:        {stats['mean_error']:.2e}")
    print(f"Max error:         {stats['max_error']:.2e}")
    print(f"F > 0.9999:        {stats['fidelity_gt_9999']*100:.2f}%")
    print(f"F > 0.99999:       {stats['fidelity_gt_99999']*100:.2f}%")
    
    # Save raw data
    df = pd.DataFrame({
        'matrix_id': range(len(fidelities)),
        'fidelity': fidelities,
        'error': errors
    })
    df.to_csv('results/phase1/fidelity/Ph1_Fidelity_Log_N8_100runs.csv', index=False)
    
    # Save statistics
    with open('results/phase1/fidelity/Ph1_Fidelity_Stats_N8.json', 'w') as f:
        json.dump(stats, f, indent=2)
    
    # Plot histogram
    plt.figure(figsize=(10, 6))
    plt.hist(fidelities, bins=30, edgecolor='black', alpha=0.7)
    plt.axvline(0.9999, color='r', linestyle='--', label='0.9999')
    plt.xlabel('Fidelity')
    plt.ylabel('Count')
    plt.title(f'Fidelity Distribution (N={N})')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig('figures/phase1/Fig3_Fidelity_Histogram.png', dpi=300)
    plt.close()
    
    print("\nFidelity validation complete!")
    print("Files saved in results/phase1/fidelity/")
else:
    print("No successful fidelity calculations")
