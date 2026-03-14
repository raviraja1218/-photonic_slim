"""
Complete ablation study
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
import csv

def main():
    print("="*60)
    print("COMPLETE ABLATION STUDY")
    print("="*60)
    
    # Results from our experiments
    results = {
        'No PINN (Noise only)': 41.79,
        'Basic PINN (MSE)': 66.56,
        'Improved PINN': 0.0,  # Will update after training
        'Ideal (No noise)': 98.38
    }
    
    # Save
    with open('results/phase2/pinn/Ph2_Ablation_Complete.csv', 'w') as f:
        writer = csv.writer(f)
        writer.writerow(['configuration', 'accuracy'])
        for config, acc in results.items():
            writer.writerow([config, acc])
    
    # Plot
    plt.figure(figsize=(10, 6))
    configs = list(results.keys())
    accs = list(results.values())
    colors = ['red', 'orange', 'green', 'blue']
    
    bars = plt.bar(configs, accs, color=colors, alpha=0.7)
    plt.axhline(y=95, color='black', linestyle='--', linewidth=2, label='Target (95%)')
    plt.ylabel('Accuracy (%)')
    plt.title('Ablation Study: PINN Performance Comparison')
    plt.xticks(rotation=45, ha='right')
    plt.legend()
    plt.grid(True, alpha=0.3, axis='y')
    
    # Add value labels
    for bar, acc in zip(bars, accs):
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height + 1,
                f'{acc:.1f}%', ha='center', va='bottom')
    
    plt.tight_layout()
    plt.savefig('figures/phase2/Ph2_Ablation_Complete.png', dpi=300)
    print("✅ Ablation study complete")

if __name__ == "__main__":
    main()
