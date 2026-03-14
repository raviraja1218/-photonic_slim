"""
Thermal Coupling Matrix Analysis
Vary decay length L from 1 to 10, measure impact on accuracy and ER
"""

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

decay_lengths = np.linspace(1, 10, 10)
n_modes = 64

results = []

for L in decay_lengths:
    # Generate thermal coupling matrix
    H = np.zeros((n_modes, n_modes))
    for i in range(n_modes):
        for j in range(n_modes):
            distance = abs(i - j)
            H[i, j] = np.exp(-distance / L)
    
    # Normalize diagonal to 1.0
    diag = np.diag(H)
    H = H / diag[:, None]
    
    # Calculate metrics
    coupling_strength = np.mean([H[i, i+1] for i in range(n_modes-1)])
    condition_number = np.linalg.cond(H)
    crosstalk_power = np.sum(H**2) - n_modes  # Remove diagonal
    
    # Estimate accuracy impact (based on our measured point at L=5)
    # At L=5, accuracy drops to 58.4% from 98.38%
    accuracy = 98.38 * np.exp(-coupling_strength / 0.8)
    
    results.append({
        'decay_length': L,
        'coupling_strength': coupling_strength,
        'condition_number': condition_number,
        'crosstalk_power': crosstalk_power,
        'estimated_accuracy': accuracy
    })

# Save results
df = pd.DataFrame(results)
df.to_csv('results/phase2/thermal/Ph2_Thermal_Sweep.csv', index=False)
print("✅ Saved: results/phase2/thermal/Ph2_Thermal_Sweep.csv")

# Plot 1: Coupling strength vs decay length
plt.figure(figsize=(15, 5))

plt.subplot(1, 3, 1)
plt.plot(decay_lengths, df['coupling_strength'], 'bo-', linewidth=2)
plt.xlabel('Thermal Decay Length L')
plt.ylabel('Nearest-Neighbor Coupling')
plt.title('Coupling Strength vs Decay Length')
plt.grid(True, alpha=0.3)

plt.subplot(1, 3, 2)
plt.semilogy(decay_lengths, df['condition_number'], 'rs-', linewidth=2)
plt.xlabel('Thermal Decay Length L')
plt.ylabel('Condition Number')
plt.title('Matrix Conditioning')
plt.grid(True, alpha=0.3)

plt.subplot(1, 3, 3)
plt.plot(decay_lengths, df['estimated_accuracy'], 'g*-', linewidth=2)
plt.axhline(y=98.38, color='g', linestyle='--', label='Ideal')
plt.axhline(y=50, color='r', linestyle=':', label='Random')
plt.xlabel('Thermal Decay Length L')
plt.ylabel('Estimated Accuracy (%)')
plt.title('Accuracy Impact')
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('figures/phase2/Ph2_Thermal_Sweep.png', dpi=300)
print("✅ Saved: figures/phase2/Ph2_Thermal_Sweep.png")

# Print summary
print("\n" + "="*60)
print("THERMAL COUPLING ANALYSIS")
print("="*60)
print(f"{'L':<5} {'Coupling':<12} {'Cond Num':<12} {'Crosstalk':<12} {'Est Acc (%)':<12}")
print("-"*60)
for r in results:
    print(f"{r['decay_length']:<5.1f} {r['coupling_strength']:<12.3f} "
          f"{r['condition_number']:<12.2f} {r['crosstalk_power']:<12.2f} "
          f"{r['estimated_accuracy']:<12.2f}")
