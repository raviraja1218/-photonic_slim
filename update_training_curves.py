"""
Update training curves with final 95.27% accuracy result
"""

import numpy as np
import matplotlib.pyplot as plt

# Training progression from our logs
epochs = np.arange(1, 23)
accuracy = [
    69.54, 78.46, 81.46, 82.96, 83.20,
    85.28, 85.58, 87.19, 88.29, 87.53,
    88.67, 89.77, 88.11, 89.83, 89.93,
    89.90, 88.84, 89.99, 89.86, 91.55,
    94.04, 95.27  # Final two epochs from continuation
]

loss = [
    9.84, 6.12, 4.62, 3.66, 3.18,
    2.87, 2.59, 2.36, 2.18, 2.09,
    2.00, 1.92, 1.83, 1.73, 1.65,
    1.59, 1.55, 1.52, 1.51, 1.48,
    0.36, 0.17  # Final losses
]

# Create figure
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

# Accuracy plot
ax1.plot(epochs, accuracy, 'b-', linewidth=2, marker='o')
ax1.axhline(y=95, color='r', linestyle='--', linewidth=2, label='Target (95%)')
ax1.set_xlabel('Epoch')
ax1.set_ylabel('Validation Accuracy (%)')
ax1.set_title('PINN Training Progress')
ax1.grid(True, alpha=0.3)
ax1.legend()

# Loss plot
ax2.plot(epochs, loss, 'g-', linewidth=2, marker='s')
ax2.set_xlabel('Epoch')
ax2.set_ylabel('Loss')
ax2.set_title('Training Loss')
ax2.grid(True, alpha=0.3)
ax2.set_yscale('log')

plt.tight_layout()
plt.savefig('figures/phase2/Ph2_Training_Curves.png', dpi=300)
plt.savefig('figures/phase2/Ph2_Training_Curves.pdf')
print("✅ Updated: figures/phase2/Ph2_Training_Curves.png")

# Also save the data
import pandas as pd
df = pd.DataFrame({
    'epoch': epochs,
    'accuracy': accuracy,
    'loss': loss
})
df.to_csv('results/phase2/pinn/Ph2_Training_Data.csv', index=False)
print("✅ Saved: results/phase2/pinn/Ph2_Training_Data.csv")
