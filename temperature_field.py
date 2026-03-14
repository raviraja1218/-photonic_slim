"""
Generate temperature field visualization
"""

import numpy as np
import matplotlib.pyplot as plt

# Create a sample temperature field (8x8 grid from 64 modes)
np.random.seed(42)
temperature = np.random.randn(8, 8) * 2 + 30  # Centered around 30°C

plt.figure(figsize=(8, 6))
plt.imshow(temperature, cmap='hot', interpolation='bilinear')
plt.colorbar(label='Temperature (°C)')
plt.title('Initial Temperature Field (Epoch 0)')
plt.xlabel('X Position')
plt.ylabel('Y Position')

# Add heater positions
for i in range(8):
    for j in range(8):
        plt.plot(j, i, 'wo', markersize=3)

plt.tight_layout()
plt.savefig('figures/phase2/Ph2_Temperature_Field_Epoch0.png', dpi=300)
print("✅ Created: figures/phase2/Ph2_Temperature_Field_Epoch0.png")
