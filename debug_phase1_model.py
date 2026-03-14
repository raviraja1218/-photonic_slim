"""
Debug Phase 1 model file
"""

import torch
import glob
import os

# Find Phase 1 model
run_dirs = glob.glob('results/phase1/mnist/run_*')
latest_run = max(run_dirs, key=os.path.getctime)
model_path = os.path.join(latest_run, 'best_model.pt')

print(f"Examining model: {model_path}")
print("="*60)

# Load the checkpoint
checkpoint = torch.load(model_path, map_location='cpu')

print(f"Checkpoint type: {type(checkpoint)}")

if isinstance(checkpoint, dict):
    print(f"\nDictionary keys: {list(checkpoint.keys())}")
    
    # Check if it's a state dict or full checkpoint
    if 'model_state_dict' in checkpoint:
        state_dict = checkpoint['model_state_dict']
        print("\nFound 'model_state_dict' key")
    else:
        state_dict = checkpoint
        print("\nAssuming checkpoint is the state dict")
    
    print(f"\nState dict contains {len(state_dict)} keys")
    print("\nFirst 10 keys:")
    for i, (key, value) in enumerate(list(state_dict.items())[:10]):
        print(f"  {i}: {key} - shape {value.shape}")
    
    # Look for classifier weights
    print("\nLooking for classifier weights:")
    for key in state_dict.keys():
        if 'classifier' in key:
            print(f"  Found: {key}")
    
    # Try to compute expected accuracy by checking weights
    if 'classifier.3.weight' in state_dict:
        print("\n✅ Classifier weights found - model should work")
    else:
        print("\n❌ Classifier weights missing - model corrupted")
        
else:
    print(f"Unexpected checkpoint type: {type(checkpoint)}")

print("\n" + "="*60)
