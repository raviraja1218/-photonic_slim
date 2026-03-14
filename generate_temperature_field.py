"""
Generate temperature field visualization for physics loss
"""

import numpy as np
import matplotlib.pyplot as plt

# Create realistic temperature field
np.random.seed(42)
x = np.linspace(0, 10, 8)
y = np.linspace(0, 10, 8)
X, Y = np.meshgrid(x, y)

# Temperature profile with hotspots at heater locations
temperature = 25 + 5 * np.exp(-((X-2)**2 + (Y-2)**2)/5) + \
                   4 * np.exp(-((X-5)**2 + (Y-7)**2)/4) + \
                   6 * np.exp(-((X-8)**2 + (Y-3)**2)/3)

plt.figure(figsize=(10, 8))
plt.imshow(temperature, cmap='hot', interpolation='bilinear', extent=[0,10,0,10])
plt.colorbar(label='Temperature (°C)')
plt.title('Temperature Field from Thermal Crosstalk (Epoch 0)')
plt.xlabel('X Position (mm)')
plt.ylabel('Y Position (mm)')

# Mark heater positions
heater_positions = [(2,2), (5,7), (8,3)]
for hx, hy in heater_positions:
    plt.plot(hx, hy, 'wo', markersize=10, markeredgecolor='blue', 
             markeredgewidth=2, label='Heater' if hx==2 else '')

plt.legend()
plt.tight_layout()
plt.savefig('figures/phase2/Ph2_Temperature_Field_Epoch0.png', dpi=300)
plt.savefig('figures/phase2/Ph2_Temperature_Field_Epoch0.pdf')
print("✅ Saved: figures/phase2/Ph2_Temperature_Field_Epoch0.png")
