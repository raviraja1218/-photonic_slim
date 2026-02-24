"""
Hyperparameter Sweep for MNIST Training
Tests different learning rates and batch sizes
"""

import subprocess
import json
import numpy as np
from datetime import datetime
import os

# Hyperparameter grid
learning_rates = [1e-4, 5e-4, 1e-3, 5e-3]
batch_sizes = [32, 64, 128]

results = []

for lr in learning_rates:
    for bs in batch_sizes:
        print(f"\n{'='*60}")
        print(f"Testing: LR={lr}, Batch Size={bs}")
        print(f"{'='*60}")
        
        # Create modified training script
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Run training with current hyperparameters
        cmd = [
            "python", "src/training/train_mnist_baseline.py",
            "--lr", str(lr),
            "--batch_size", str(bs),
            "--epochs", "30",  # Fewer epochs for sweep
            "--run_name", f"sweep_lr{lr}_bs{bs}"
        ]
        
        # Execute
        result = subprocess.run(cmd, capture_output=True, text=True)
        
        # Parse best accuracy from output (simplified - in practice, read from results file)
        # For now, we'll simulate by reading the summary file
        try:
            with open('results/phase1/mnist/Ph1_MNIST_Summary.json', 'r') as f:
                summary = json.load(f)
                best_acc = summary.get('best_accuracy', 0)
        except:
            best_acc = 0
        
        results.append({
            'learning_rate': lr,
            'batch_size': bs,
            'best_accuracy': best_acc
        })
        
        print(f"Best accuracy: {best_acc:.2f}%")

# Save sweep results
with open('results/phase1/mnist/Ph1_MNIST_HPSweep_results.json', 'w') as f:
    json.dump(results, f, indent=2)

# Create visualization
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

df = pd.DataFrame(results)
pivot = df.pivot('learning_rate', 'batch_size', 'best_accuracy')

plt.figure(figsize=(10, 8))
sns.heatmap(pivot, annot=True, fmt='.2f', cmap='viridis')
plt.title('Hyperparameter Sweep: Best Accuracy (%)')
plt.tight_layout()
plt.savefig('figures/phase1/Fig4_MNIST_HPSweep.png', dpi=300)
plt.savefig('figures/phase1/Fig4_MNIST_HPSweep.pdf')
plt.close()

print("\nHyperparameter sweep complete!")
