"""
Generate ablation study CSV and figure
"""

import matplotlib.pyplot as plt
import numpy as np
import csv

# Results from our experiments
results = {
    'No PINN (Noise only)': 41.73,
    'Basic PINN (50%)': 50.29,
    '5-Stage PINN (74%)': 74.80,
    'Teacher-Student (91%)': 91.55,
    'Final PINN (95%)': 95.27,
    'Ideal (No noise)': 98.38
}

# Save CSV
with open('results/phase2/pinn/Ph2_Ablation_Comparison.csv', 'w') as f:
    writer = csv.writer(f)
    writer.writerow(['configuration', 'accuracy_percent'])
    for config, acc in results.items():
        writer.writerow([config, acc])

print("✅ Saved: results/phase2/pinn/Ph2_Ablation_Comparison.csv")

# Create figure
plt.figure(figsize=(12, 6))
configs = list(results.keys())
accs = list(results.values())
colors = ['red', 'orange', 'gold', 'lightgreen', 'green', 'blue']

bars = plt.bar(configs, accs, color=colors, alpha=0.8)
plt.axhline(y=95, color='black', linestyle='--', linewidth=2, label='Target (95%)')
plt.axhline(y=60, color='gray', linestyle=':', linewidth=1.5, label='60% Baseline')
plt.ylabel('Accuracy (%)')
plt.title('Ablation Study: PINN Architectures Comparison')
plt.xticks(rotation=45, ha='right')
plt.legend()
plt.grid(True, alpha=0.3, axis='y')

# Add value labels
for bar, acc in zip(bars, accs):
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2., height + 1,
             f'{acc:.1f}%', ha='center', va='bottom', fontweight='bold')

plt.tight_layout()
plt.savefig('figures/phase2/Ph2_Ablation_Figure.png', dpi=300)
plt.savefig('figures/phase2/Ph2_Ablation_Figure.pdf')
print("✅ Saved: figures/phase2/Ph2_Ablation_Figure.png")
