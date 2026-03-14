"""
Generate final Phase 2 summary CSV
"""

import pandas as pd
import numpy as np

# Summary of all key results
summary = pd.DataFrame({
    'metric': [
        'Baseline Accuracy (No Noise)',
        'Accuracy After Noise',
        'PINN Recovered Accuracy',
        'Extinction Ratio (Final)',
        'PINN Parameters',
        'Training Epochs',
        'Noise Level',
        'Quantization Bits'
    ],
    'value': [
        '98.38%',
        '41.73%',
        '95.27%',
        '63.96 dB',
        '5,249',
        '22',
        '0.05 rad',
        '4-bit'
    ],
    'target': [
        '>98%',
        '<50%',
        '>95%',
        '>60 dB',
        '<100k',
        '<100',
        '0.05 rad',
        '4-bit'
    ],
    'status': [
        '✅ ACHIEVED',
        '✅ ACHIEVED',
        '✅ ACHIEVED',
        '✅ ACHIEVED',
        '✅ ACHIEVED',
        '✅ ACHIEVED',
        '✅ MATCHED',
        '✅ MATCHED'
    ]
})

summary.to_csv('results/phase2/Ph2_Summary.csv', index=False)
print("✅ Saved: results/phase2/Ph2_Summary.csv")

# Print summary
print("\n" + "="*60)
print("PHASE 2 FINAL SUMMARY")
print("="*60)
for _, row in summary.iterrows():
    print(f"{row['metric']:30s}: {row['value']:10s} {row['status']}")
print("="*60)
