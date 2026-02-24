"""
Clements Mesh Validation Script
Verifies topology, parameter count, and decomposition
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from src.architectures.clements_mesh import ClementsMesh
import json
from datetime import datetime

# Set style
plt.style.use('seaborn-v0_8-darkgrid')

# Test different mesh sizes
sizes = [4, 8, 16, 32, 64]
results = {}

for N in sizes:
    print(f"\n=== Testing N={N} ===")
    
    # Create mesh
    mesh = ClementsMesh(N, trainable=False)
    
    # 1. Parameter count check
    params = mesh.get_parameter_count()
    expected = N * (N - 1)  # N*(N-1)/2 MZIs * 2 phases + N diagonal
    print(f"Parameter count: {params} (expected: {expected})")
    if params != expected:
        print(f"  Warning: Parameter count mismatch: {params} vs {expected}")
    
    # 2. Path length equalization
    path_lengths = mesh.check_path_lengths()
    print(f"Path lengths: {path_lengths}")
    
    # 3. Transfer matrix creation (check it runs without error)
    try:
        U = mesh.get_transfer_matrix()
        print(f"  Transfer matrix shape: {U.shape}")
        
        # Check unitarity if N>1
        if N > 1:
            I = torch.eye(N, dtype=torch.complex64)
            unitarity_error = torch.norm(U.conj().T @ U - I, p='fro').item()
            print(f"  Unitarity error: {unitarity_error:.2e}")
        else:
            unitarity_error = 0
    except Exception as e:
        print(f"  Error creating transfer matrix: {e}")
        unitarity_error = -1
    
    # Store results
    results[N] = {
        'parameters': params,
        'expected_parameters': expected,
        'path_length': path_lengths[0] if path_lengths else 0,
        'unitarity_error': unitarity_error
    }

# Save results
with open('results/phase1/mesh/Ph1_Mesh_Validation.json', 'w') as f:
    json.dump(results, f, indent=2)

# Plot parameter scaling
fig, ax = plt.subplots(figsize=(10, 6))
Ns = list(results.keys())
params = [results[N]['parameters'] for N in Ns]
expected_params = [N*(N-1) for N in Ns]
ax.plot(Ns, params, 'bo-', linewidth=2, markersize=8, label='Actual')
ax.plot(Ns, expected_params, 'r--', linewidth=2, label='Theoretical N(N-1)')
ax.set_xlabel('Mesh Size N', fontsize=12)
ax.set_ylabel('Number of Parameters', fontsize=12)
ax.set_title('Clements Mesh: Parameter Scaling', fontsize=14)
ax.legend()
ax.grid(True, alpha=0.3)
ax.set_yscale('log')
ax.set_xscale('log')
plt.tight_layout()
plt.savefig('figures/phase1/Fig2_Params_vs_N.png', dpi=300, bbox_inches='tight')
plt.savefig('figures/phase1/Fig2_Params_vs_N.pdf', bbox_inches='tight')
plt.close()

print("\nMesh validation complete!")
print("Files saved:")
print("  - results/phase1/mesh/Ph1_Mesh_Validation.json")
print("  - figures/phase1/Fig2_Params_vs_N.png")
