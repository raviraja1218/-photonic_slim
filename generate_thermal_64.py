"""
Generate 64×64 thermal coupling matrix and visualizations
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Create 64×64 thermal coupling matrix
n_modes = 64
decay_length = 5.0

H = np.zeros((n_modes, n_modes))
for i in range(n_modes):
    for j in range(n_modes):
        distance = abs(i - j)
        H[i, j] = np.exp(-distance / decay_length)

# Normalize diagonal to 1.0
diag = np.diag(H)
H = H / diag[:, None]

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

# Create crosstalk profile
distances = np.arange(10)
coupling = [np.mean([H[i, i+d] for i in range(n_modes-d)]) for d in distances]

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
plt.tight_layout()
plt.savefig('figures/phase2/Ph2_Thermal_Decay_Profile.png', dpi=300)
print("✅ Saved: figures/phase2/Ph2_Thermal_Decay_Profile.png")
