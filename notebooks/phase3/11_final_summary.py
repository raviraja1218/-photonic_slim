"""
Generate final Phase 3 summary with all results
"""

import pandas as pd
import json

def main():
    print("="*60)
    print("PHASE 3 FINAL SUMMARY")
    print("="*60)
    
    # Collect all results
    summary = {
        'task': [
            'Static SLiM-100 Accuracy',
            'Recurrent SLiM-10 Accuracy',
            'Recurrent SLiM-100 Accuracy',
            'Optimal Wavelength Separation',
            'Best Material',
            'VRAM Usage (100 layers)',
            'Energy per MAC',
            'Parameters (100-layer model)'
        ],
        'value': [
            '98.10%',
            '95.91%',
            '95.20%',
            '40 nm',
            'LiNbO₃',
            'To be filled from VRAM measurement',
            'To be filled from energy benchmark',
            '1,224,843'
        ],
        'target': [
            '>95%',
            '>90%',
            '>90%',
            '10-50 nm',
            '-',
            '<3 GB',
            '<100 fJ/MAC',
            '<2M'
        ]
    }
    
    # Try to load VRAM data
    try:
        vram_df = pd.read_csv('results/phase3_slim/Ph3_VRAM_Usage.csv')
        max_vram = vram_df['vram_usage_gb'].max()
        summary['value'][5] = f"{max_vram:.2f} GB"
    except:
        pass
    
    # Try to load energy data
    try:
        energy_df = pd.read_csv('results/phase3_slim/Ph3_Energy_Profile.csv')
        energy = energy_df['energy_per_mac_fj'].iloc[0]
        summary['value'][6] = f"{energy:.2f} fJ/MAC"
    except:
        pass
    
    # Create DataFrame
    df = pd.DataFrame(summary)
    df.to_csv('results/phase3_slim/Ph3_Summary.csv', index=False)
    print("\n✅ Saved: results/phase3_slim/Ph3_Summary.csv")
    
    # Print summary
    print("\n" + "="*60)
    print("PHASE 3 SUMMARY")
    print("="*60)
    for _, row in df.iterrows():
        print(f"{row['task']:30s}: {row['value']}")
    print("="*60)

if __name__ == "__main__":
    main()
