"""
MZI Visualization Script
Generates transmission curves and phase space plots
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from src.architectures.mzi_block import MZIBlock
import json
from datetime import datetime

# Set style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

# Parameters
n_points = 100
thetas = torch.linspace(0, 2*np.pi, n_points)
phis = torch.linspace(0, 2*np.pi, n_points)

# 1. Transmission vs Theta (Bar and Cross)
print("Generating transmission curve...")
trans_bar = []
trans_cross = []

for theta in thetas:
    mzi = MZIBlock(init_theta=theta.item(), init_phi=0.0)
    T = mzi.get_transfer_matrix()
    trans_bar.append(abs(T[0,0])**2)  # Bar state power
    trans_cross.append(abs(T[1,0])**2)  # Cross state power

# Plot transmission curve
fig, ax = plt.subplots(figsize=(10, 6))
ax.plot(thetas/np.pi, trans_bar, 'b-', linewidth=2, label='Bar State (P₁)')
ax.plot(thetas/np.pi, trans_cross, 'r--', linewidth=2, label='Cross State (P₂)')
ax.set_xlabel('θ / π', fontsize=12)
ax.set_ylabel('Transmission', fontsize=12)
ax.set_title('MZI Transmission vs Internal Phase θ', fontsize=14)
ax.legend(fontsize=11)
ax.grid(True, alpha=0.3)
ax.set_ylim(-0.05, 1.05)
plt.tight_layout()
plt.savefig('figures/phase1/Fig1_MZI_Transmission.png', dpi=300, bbox_inches='tight')
plt.savefig('figures/phase1/Fig1_MZI_Transmission.pdf', bbox_inches='tight')
plt.close()

# 2. Phase Space Heatmap
print("Generating phase space heatmap...")
Theta, Phi = torch.meshgrid(thetas, phis, indexing='ij')
unitarity_error = torch.zeros_like(Theta)

for i in range(n_points):
    for j in range(n_points):
        mzi = MZIBlock(init_theta=Theta[i,j].item(), init_phi=Phi[i,j].item())
        unitarity_error[i,j] = mzi.get_unitarity_error()

# Plot heatmap
fig, ax = plt.subplots(figsize=(10, 8))
im = ax.imshow(unitarity_error.numpy(), extent=[0, 2, 0, 2], 
               origin='lower', cmap='viridis', aspect='auto')
ax.set_xlabel('φ / π', fontsize=12)
ax.set_ylabel('θ / π', fontsize=12)
ax.set_title('MZI Unitarity Error (log scale)', fontsize=14)
plt.colorbar(im, ax=ax, label='log₁₀(Error)')
plt.tight_layout()
plt.savefig('figures/phase1/Fig1_MZI_PhaseSpace.png', dpi=300, bbox_inches='tight')
plt.savefig('figures/phase1/Fig1_MZI_PhaseSpace.pdf', bbox_inches='tight')
plt.close()

# 3. Save data
results = {
    "timestamp": datetime.now().isoformat(),
    "thetas": thetas.tolist(),
    "trans_bar": trans_bar,
    "trans_cross": trans_cross,
    "phase_space_error": unitarity_error.tolist()
}

with open('results/phase1/mzi/Ph1_MZI_Transmission_Curve.csv', 'w') as f:
    f.write("theta_rad,theta_pi,trans_bar,trans_cross\n")
    for i, theta in enumerate(thetas):
        f.write(f"{theta.item()},{theta.item()/np.pi},{trans_bar[i]},{trans_cross[i]}\n")

with open('results/phase1/mzi/Ph1_MZI_PhaseSpace.csv', 'w') as f:
    f.write("theta_rad,phi_rad,error\n")
    for i in range(n_points):
        for j in range(n_points):
            f.write(f"{Theta[i,j].item()},{Phi[i,j].item()},{unitarity_error[i,j].item()}\n")

print("MZI visualization complete!")
print("Files saved:")
print("  - figures/phase1/Fig1_MZI_Transmission.png")
print("  - figures/phase1/Fig1_MZI_PhaseSpace.png")
print("  - results/phase1/mzi/Ph1_MZI_Transmission_Curve.csv")
