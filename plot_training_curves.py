"""
Generate training curves from PINN training data
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Load data
data = pd.read_csv('results/phase2/pinn/Ph2_Extinction_Ratio_Recovery.csv')

plt.figure(figsize=(12, 5))

# Plot 1: Training ER over epochs
plt.subplot(1, 2, 1)
plt.plot(data['epoch'], data['train_er_db'], 'b-', linewidth=2, marker='o', label='Training ER')
plt.axhline(y=60, color='r', linestyle='--', linewidth=2, label='Target (60 dB)')
plt.xlabel('Epoch')
plt.ylabel('Extinction Ratio (dB)')
plt.title('PINN Training Progress')
plt.grid(True, alpha=0.3)
plt.legend()

# Plot 2: Validation ER (epoch 10 only)
plt.subplot(1, 2, 2)
valid_data = data.dropna()
plt.bar(['Validation'], [valid_data['val_er_db'].iloc[0]], color='g', alpha=0.7)
plt.axhline(y=60, color='r', linestyle='--', linewidth=2, label='Target (60 dB)')
plt.ylabel('Extinction Ratio (dB)')
plt.title(f'Validation ER: {valid_data["val_er_db"].iloc[0]:.2f} dB')
plt.grid(True, alpha=0.3, axis='y')
plt.legend()

plt.tight_layout()
plt.savefig('figures/phase2/Ph2_Training_Curves.png', dpi=300)
plt.savefig('figures/phase2/Ph2_Training_Curves.pdf')
print("✅ Created: figures/phase2/Ph2_Training_Curves.png")

# Also save raw data plot
plt.figure(figsize=(10, 6))
plt.plot(data['epoch'], data['train_er_db'], 'b-', linewidth=2, marker='o', markersize=8, label='Training')
plt.scatter([10], [64.43], color='r', s=200, marker='*', label='Validation (64.43 dB)', zorder=5)
plt.axhline(y=60, color='g', linestyle='--', linewidth=2, label='Target (60 dB)')
plt.xlabel('Epoch')
plt.ylabel('Extinction Ratio (dB)')
plt.title('PINN Extinction Ratio Recovery')
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig('figures/phase2/Ph2_Extinction_Recovery.png', dpi=300)
print("✅ Created: figures/phase2/Ph2_Extinction_Recovery.png")
