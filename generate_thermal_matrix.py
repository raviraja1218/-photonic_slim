"""
Generate thermal coupling matrix and visualizations
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from src.physics.thermal_crosstalk import ThermalCrosstalk

# Create thermal model
thermal = ThermalCrosstalk(n_modes=64, decay_length=5.0)

# Get coupling matrix
H = thermal.get_coupling_matrix()

# Save matrix
np.save('results/phase2/thermal/Ph2_Thermal_Coupling_Matrix.npy', H)
print("✅ Saved: results/phase2/thermal/Ph2_Thermal_Coupling_Matrix.npy")

# Create heatmap
plt.figure(figsize=(10, 8))
sns.heatmap(H[:16, :16], cmap='hot', cbar_kws={'label': 'Coupling Strength'})
plt.title('Thermal Coupling Matrix H (First 16 modes)')
plt.xlabel('Heater Index')
plt.ylabel('Heater Index')
plt.tight_layout()
plt.savefig('figures/phase2/Ph2_Thermal_Coupling_Heatmap.png', dpi=300)
plt.savefig('figures/phase2/Ph2_Thermal_Coupling_Heatmap.pdf')
print("✅ Saved: figures/phase2/Ph2_Thermal_Coupling_Heatmap.png")

# Calculate crosstalk profile
distances = np.arange(10)
coupling = [np.mean([H[i, i+d] for i in range(64-d)]) for d in distances]

# Save profile
profile_data = np.column_stack([distances, coupling])
np.savetxt('results/phase2/thermal/Ph2_Thermal_Crosstalk_Profile.csv', 
           profile_data, delimiter=',', 
           header='distance,mean_coupling', comments='')
print("✅ Saved: results/phase2/thermal/Ph2_Thermal_Crosstalk_Profile.csv")

# Plot profile
plt.figure(figsize=(8, 5))
plt.plot(distances, coupling, 'bo-', linewidth=2)
plt.xlabel('Distance (heaters)')
plt.ylabel('Mean Coupling Strength')
plt.title('Thermal Crosstalk Decay Profile')
plt.grid(True, alpha=0.3)
plt.yscale('log')
plt.tight_layout()
plt.savefig('figures/phase2/Ph2_Thermal_Decay_Profile.png', dpi=300)
print("✅ Saved: figures/phase2/Ph2_Thermal_Decay_Profile.png")

print("\n📊 Thermal Matrix Stats:")
print(f"   Diagonal mean: {np.mean(np.diag(H)):.3f}")
print(f"   First off-diagonal mean: {np.mean([H[i,i+1] for i in range(63)]):.3f}")
print(f"   Second off-diagonal mean: {np.mean([H[i,i+2] for i in range(62)]):.3f}")
