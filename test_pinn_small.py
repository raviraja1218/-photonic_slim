"""
Test PINN training with fewer epochs
"""

import torch
from src.training.phase2.train_pinn_fixed import main as train_main

# Override config for testing
import sys
sys.argv = ['', '--epochs', '5']

# Run test
if __name__ == "__main__":
    print("Testing PINN with 5 epochs...")
    train_main()
