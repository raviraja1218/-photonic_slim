"""
Measure VRAM usage for different virtual depths
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import pandas as pd
import subprocess
import re
import time

from src.architectures.slim_working import WorkingSLiM

def get_gpu_memory():
    """Get current GPU memory usage in MB"""
    result = subprocess.run(['nvidia-smi', '--query-gpu=memory.used', '--format=csv,noheader,nounits'], 
                           capture_output=True, text=True)
    return int(result.stdout.strip())

def measure_vram(depth, batch_size=64):
    """Measure peak VRAM usage for given depth"""
    device = 'cuda'
    
    # Clear cache
    torch.cuda.empty_cache()
    time.sleep(1)
    
    # Initial memory
    initial_mem = get_gpu_memory()
    
    # Create model and data
    model = WorkingSLiM(virtual_depth=depth).to(device)
    optimizer = torch.optim.Adam(model.parameters())
    
    # Dummy batch
    x = torch.randn(batch_size, 1, 28, 28).to(device)
    target = torch.randint(0, 10, (batch_size,)).to(device)
    
    # Forward/backward to allocate memory
    output = model(x)
    loss = output.sum()
    loss.backward()
    optimizer.step()
    
    # Force synchronization
    torch.cuda.synchronize()
    time.sleep(1)
    
    # Peak memory
    peak_mem = get_gpu_memory()
    
    # Cleanup
    del model, x, target, output
    torch.cuda.empty_cache()
    
    return peak_mem - initial_mem

def main():
    print("="*60)
    print("VRAM USAGE MEASUREMENT")
    print("="*60)
    
    depths = [1, 10, 20, 30, 40, 50, 75, 100]
    results = []
    
    for depth in depths:
        print(f"\nMeasuring VRAM for depth = {depth}...")
        vram_mb = measure_vram(depth)
        results.append({
            'virtual_depth': depth,
            'vram_usage_mb': vram_mb,
            'vram_usage_gb': vram_mb / 1024
        })
        print(f"Depth {depth}: {vram_mb} MB ({vram_mb/1024:.2f} GB)")
    
    # Save results
    df = pd.DataFrame(results)
    df.to_csv('results/phase3_slim/Ph3_VRAM_Usage.csv', index=False)
    print("\n✅ Saved: results/phase3_slim/Ph3_VRAM_Usage.csv")
    
    # Check target
    max_vram = max(df['vram_usage_gb'])
    print(f"\nMax VRAM usage: {max_vram:.2f} GB")
    print(f"Target < 3GB: {'✅ PASS' if max_vram < 3 else '❌ FAIL'}")

if __name__ == "__main__":
    main()
