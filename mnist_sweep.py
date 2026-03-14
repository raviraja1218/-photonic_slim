"""
MNIST Hyperparameter Sweep - Push to 98%
"""

import subprocess
import json
import time

# Try different learning rates and batch sizes
configs = [
    {"lr": 0.001, "batch_size": 64, "epochs": 25},  # Current config - more epochs
    {"lr": 0.0005, "batch_size": 64, "epochs": 25}, # Lower LR
    {"lr": 0.002, "batch_size": 32, "epochs": 25},  # Higher LR, smaller batch
    {"lr": 0.001, "batch_size": 128, "epochs": 25}, # Larger batch
]

best_acc = 0
best_config = None

for i, config in enumerate(configs):
    print(f"\n{'='*60}")
    print(f"Run {i+1}/{len(configs)}: LR={config['lr']}, BS={config['batch_size']}")
    print(f"{'='*60}")
    
    # Run training with these parameters
    cmd = [
        "python", "train_mnist_phase1.py",
        "--lr", str(config['lr']),
        "--batch_size", str(config['batch_size']),
        "--epochs", str(config['epochs'])
    ]
    
    # This will run and we'll check results after
    # For now, let's create a modified training script that accepts arguments

print("Creating modified training script with arguments...")
