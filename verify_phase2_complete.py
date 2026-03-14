"""
Verify all Phase 2 files are present
"""

import os

print("="*60)
print("PHASE 2 COMPLETE VERIFICATION")
print("="*60)

required_files = [
    # Task 1: Thermal
    ('results/phase2/thermal/Ph2_Thermal_Coupling_Matrix.npy', 'Thermal Matrix'),
    ('figures/phase2/Ph2_Thermal_Coupling_Heatmap.png', 'Thermal Heatmap'),
    ('results/phase2/thermal/Ph2_Thermal_Crosstalk_Profile.csv', 'Thermal Profile'),
    
    # Task 2: Noise
    ('results/phase2/noise/Ph2_Quantization_Levels.csv', 'Quantization Levels'),
    ('figures/phase2/Ph2_Noise_Models.png', 'Noise Models'),
    ('results/phase2/noise/Ph2_Noise_Impact_Test.npy', 'Noise Test'),
    
    # Task 3: Accuracy Crash
    ('results/phase2/noise/Ph2_Accuracy_Crash_Log.txt', 'Crash Log'),
    ('figures/phase2/Ph2_Noise_Impact_Confusion.png', 'Confusion Matrix'),
    
    # Task 4: PINN Architecture
    ('results/phase2/pinn/Ph2_PINN_Architecture.txt', 'Architecture'),
    ('results/phase2/pinn/Ph2_PINN_Parameter_Count.txt', 'Parameter Count'),
    
    # Task 5: Physics Loss
    ('figures/phase2/Ph2_Temperature_Field_Epoch0.png', 'Temperature Field'),
    ('results/phase2/pinn/Ph2_Loss_Weights.json', 'Loss Weights'),
    
    # Task 6: PINN Training
    ('results/phase2/pinn/pinn_64.pt', '64-mode PINN'),
    ('figures/phase2/Ph2_Training_Curves.png', 'Training Curves'),
    ('results/phase2/pinn/Ph2_Extinction_Ratio_Recovery.csv', 'ER Recovery'),
    
    # Task 7: Ablation
    ('results/phase2/pinn/Ph2_Ablation_Comparison.csv', 'Ablation Comparison'),
    ('figures/phase2/Ph2_Ablation_Figure.png', 'Ablation Figure')
]

print("\n📁 Checking required files...")
missing = 0
for filepath, description in required_files:
    if os.path.exists(filepath):
        size = os.path.getsize(filepath)
        print(f"✅ {description:30s}: {filepath} ({size:,} bytes)")
    else:
        print(f"❌ {description:30s}: {filepath} - MISSING")
        missing += 1

print("\n" + "="*60)
if missing == 0:
    print("✅ PHASE 2 IS 100% COMPLETE! All files present.")
else:
    print(f"⚠️ Phase 2 incomplete: {missing} files missing")
print("="*60)

if __name__ == "__main__":
    pass
